"""Carry frozen bearing choices into the finite-torque comparison on matched installations."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import bounded_bevel as motor

from atompile.fetch import atomic_json, digest
from nanollm.bevel import shafts, study
from nanollm.gears.tournament import fingerprint

PLAN = Path("configs/bevel-transfer.json")
PIN = "f930f5ecc5c151f967dc7c95dbe1b7fbc505048ee1403a72d5d1668f2d240209"
OUT = Path("reports/bevel-transfer-runs.json.gz")
RUNS = Path("runs/bevel-transfer")
CHOICE = Path("reports/bevel-selection.json")
records = motor.records


def settings():
    cfg = records.read(PLAN)
    m, base = motor.settings()
    if (
        digest(PLAN) != PIN
        or cfg["motor"] != motor.PIN
        or digest(CHOICE) != cfg["selection"]
        or cfg["roles"] != study.choices(base, "testing", records.previous("testing"))
        or m["gear"] != cfg["roles"]["reference"]
    ):
        raise ValueError("Changed bearing choice or torque controls")
    return cfg, m, base


def schedule(cfg, m, base, *, reference=False):
    """Return blocks in build order. Each case number refers to the original motor panel."""
    installed = study.conditions(dict(base, testing=m["test"]), "testing")
    options = study.designs(base)
    trials = list(motor.agenda(m, base))
    for name, k in cfg["roles"].items():
        if reference != (name == "reference"):
            continue
        for t in trials:
            panel = cfg["panels"].get(t.stage)
            if not panel or name not in panel["roles"] or t.controller not in panel["controllers"]:
                continue
            if panel["cases"] != m[t.stage]["cases"] or t.case >= panel["cases"]:
                raise ValueError("Wrong installation subset")
            design = study.candidate(base, options[k], installed[t.case])
            if reference and design != t.design:
                raise ValueError("Incorrect reference installation")
            yield k, replace(t, design=design)


def plan(jobs):
    return dict(
        protocol=PIN,
        command=digest(Path(__file__)),
        launches=len(jobs),
        order=fingerprint([(i, asdict(t)) for i, t in jobs]),
        engine=motor.plan([t for _, t in jobs]),
    )


def checked(row, job, m, base):
    k, t = job
    idx = row.get("index")
    if idx != k:
        raise ValueError("Different installed build")
    motor.check(m, base, t, {a: b for a, b in row.items() if a != "index"})
    return fingerprint(row)


def review(ctx, rows, *, reference=False):
    cfg, m, base = ctx
    jobs = list(schedule(*ctx, reference=reference))
    if len(rows) != (192 if reference else 512):
        raise ValueError("Incomplete finite-torque design comparison")
    for row, job in zip(rows, jobs, strict=True):
        checked(row, job, m, base)
    return {
        name: motor.continuation([r for r in rows if r["index"] == k])
        for name, k in cfg["roles"].items()
        if reference == (name == "reference")
    }


def baseline(ctx, records):
    cfg = ctx[0]
    rows = [
        dict(index=cfg["roles"]["reference"], **r)
        for r in records
        if r["stage"] in cfg["panels"]
        and r["controller"] in cfg["panels"][r["stage"]]["controllers"]
    ]
    review(ctx, rows, reference=True)
    return rows


def read():
    ctx = settings()
    book = json.loads(gzip.decompress(OUT.read_bytes()))
    jobs = list(schedule(*ctx))
    if (
        book["plan"] != dict(plan(jobs), build=book["plan"]["build"])
        or book["results"] != fingerprint(book["rows"])
        or book["continuation"] != review(ctx, book["rows"])
    ):
        raise ValueError("Different transferred launches")
    return book


def run(root, workers, verify):
    ctx = settings()
    _, m, base = ctx
    jobs = list(schedule(*ctx))
    meta = dict(plan(jobs), build=records.build())
    token = fingerprint(meta)
    folder = root / token
    print(folder, len(jobs), flush=True)
    if not verify:
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / ".init").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (folder / "plan.json").exists():
                atomic_json(folder / "plan.json", meta)
    if records.read(folder / "plan.json") != meta:
        raise ValueError("Changed operating plan or executable")
    support = shafts.load()

    def sample(pair):
        i, job = pair
        k, t = job
        path = folder / f"{i:04d}.json"
        if not verify and not path.exists():
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
                if not path.exists():
                    r = dict(index=k, **motor.measure(m, base, t, support))
                    atomic_json(path, dict(context=token, row=r, sha256=checked(r, job, m, base)))
        result = records.read(path)
        if result["context"] != token or result["sha256"] != checked(result["row"], job, m, base):
            raise ValueError("Changed transfer launch")
        return result["row"]

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(sample, enumerate(jobs)):
            if row is not None:
                rows.append(row)
                if len(rows) % 16 == 0:
                    print(len(rows), "of", len(jobs), "checked here", flush=True)
    if verify:
        result = dict(
            plan=meta, rows=rows, results=fingerprint(rows), continuation=review(ctx, rows)
        )
        if not OUT.exists():
            records.put(OUT, result)
        if read() != result:
            raise ValueError("Different archive")
        print(OUT, digest(OUT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RUNS)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--measure", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--read", action="store_true")
    a = p.parse_args()
    if a.read:
        print(OUT, read()["results"], digest(OUT))
    elif a.measure or a.verify:
        run(a.root, a.workers, a.verify)
    else:
        ctx = settings()
        jobs = list(schedule(*ctx))
        print(
            plan(jobs)["order"],
            len(jobs),
            "new launches",
            sum(t.trial.steps for _, t in jobs),
            "scheduled steps",
        )
