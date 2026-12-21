"""Learn a two-way mounting and motor setting under a torque constraint."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import bevel_play as play
import bounded_bevel as engine
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import data, motor, shafts, study
from nanollm.bevel import dynamics as d
from nanollm.gears.tournament import fingerprint

PLAN = Path("configs/bevel-control.json")
PIN = "edfac92683fdc802635cbbd176b5d5f15b90b0e2a87a87a08d2f951ae8a21c77"
STAGES = ("train", "validation", "test", "repeat", "duration")
ROOT = Path("runs/bevel-control")
REPORT = Path("reports")
PICK = REPORT / "bevel-selection.json"
PREV = {
    "train": None,
    "validation": "train",
    "test": "validation",
    "repeat": "validation",
    "duration": "validation",
}
NAMES = ("game", "mean")
records = engine.records


def settings():
    cfg = records.read(PLAN)
    m, base = engine.settings()
    if (
        digest(PLAN) != PIN
        or cfg["motor"] != engine.PIN
        or digest(PICK) != cfg["selection"]
        or records.read(PICK)["winner"] != cfg["design"]["center"]
    ):
        raise ValueError("Changed starting point or protocol")
    return cfg, m, base


def cases(cfg, m, base):
    def sample(s):
        return study.conditions(dict(base, testing=s), "testing")

    panels = {stage: sample(cfg[stage]) for stage in STAGES[:3]}
    earlier = [
        *sample(m["test"]),
        *(x for k in ("training", "validation", "testing") for x in study.conditions(base, k)),
    ]
    union = earlier + [x for xs in panels.values() for x in xs]
    if len({tuple(v) for v in union}) != len(union):
        raise ValueError("Repeated installation")
    for stage in STAGES[3:]:
        panels[stage] = panels["test"][: cfg[stage]["cases"]]
    return panels


def catalog(cfg, m, base):
    center = study.designs(base)[cfg["design"]["center"]]
    x, y, *rest = center
    delta = cfg["design"]["delta_angstrom"]
    p = cfg["motor_options"]
    programs = [
        ((x + a, y + b, *rest), motor.Motor(bias, gain, p["limit"], p["inertia"], p["interval_ps"]))
        for a, b, bias, gain in product(delta, delta, p["bias"], p["gain"])
    ]
    c = cfg["comparison"]
    if len(programs) != c["extra_control"] or programs[c["baseline"]] != (
        center,
        motor.Motor(*m["controllers"]["limited"]),
    ):
        raise ValueError("Wrong center or baseline")
    programs.append((center, motor.Motor(*m["controllers"][c["extra_motor"]])))
    if len(set(programs)) != 82:
        raise ValueError("Repeated physical program")
    return programs


def roles(ctx, winners):
    if set(winners) != set(NAMES) or any(
        type(i) is not int or not 0 <= i < 81 for i in winners.values()
    ):
        raise ValueError("Invalid control choice")
    cfg = ctx[0]
    menu = catalog(*ctx)
    base = cfg["comparison"]["baseline"]
    center, default = menu[base]
    chosen, settings = menu[winners["game"]]
    return dict(
        winners,
        baseline=base,
        mount=menu.index((chosen, default)),
        controller=menu.index((center, settings)),
        extra=cfg["comparison"]["extra_control"],
    )


def archive(stage):
    return REPORT / f"bevel-control-{stage}.json.gz"


def choice_path(stage):
    if stage not in STAGES[:2]:
        raise ValueError("No selections after validation")
    return REPORT / f"bevel-control-{stage}.json"


def previous(stage):
    k = PREV[stage]
    if k is None:
        return None
    lock = records.read(choice_path(k))
    if (
        lock["protocol"] != PIN
        or lock["stage"] != k
        or lock["sources"] != sources()
        or lock["archive"] != digest(archive(k))
        or lock["previous"] != fingerprint(previous(k))
    ):
        raise ValueError("Different choice or preceding measurements")
    return lock


def ids(ctx, stage, lock):
    cfg = ctx[0]
    if stage == "train":
        return list(range(81))
    if stage == "validation":
        s = lock["shortlist"]
        if set(s) != set(NAMES) or any(len(set(s[k])) != 4 or len(s[k]) != 4 for k in NAMES):
            raise ValueError("Expected two lists of four")
        return sorted(set(s["game"] + s["mean"]))
    who = roles(ctx, lock["winners"])
    if who != lock["roles"]:
        raise ValueError("Wrong comparison roles")
    return sorted({who[k] for k in cfg[stage].get("roles", cfg["comparison"]["roles"])})


def agenda(ctx, stage, lock):
    cfg, m, base = ctx
    spec = cfg[stage]
    setups = cases(*ctx)[stage]
    menu = catalog(*ctx)
    for index in ids(ctx, stage, lock):
        if type(index) is not int or not 0 <= index <= (80 if stage in STAGES[:2] else 81):
            raise ValueError("Invalid action")
        pos, control = menu[index]
        for k, row in enumerate(setups):
            gear = study.candidate(base, pos, row)
            for cold, sign in product((False, True), (1, -1)):
                q = d.Run(row[5], sign * row[6], cold, spec["dt_ps"], spec["pitches"], row[4])
                if abs(control.stride(q) * q.end / q.steps - control.interval_ps) > 1e-12:
                    raise ValueError("Inexact feedback cadence")
                yield index, engine.Trial(stage, k, f"program-{index}", gear, q, control)


def sources():
    files = [Path(__file__), Path(play.__file__)]
    return {**engine.plan([])["sources"], **{p.name: digest(p) for p in files}}


def plan(stage, jobs, lock):
    return dict(
        protocol=PIN,
        stage=stage,
        sources=sources(),
        previous=fingerprint(lock),
        count=len(jobs),
        order=fingerprint([(i, asdict(t)) for i, t in jobs]),
    )


def measure(ctx, job, support):
    _, m, base = ctx
    i, t = job
    sim = motor.solve(t.design, t.trial, support, t.setting)
    r = motor.grade(motor.summarize(sim), base["gates"], tolerance=m["tolerance"])
    # Keep the ordinary eight-pitch digest and a second through the entire startup ramp.
    ordinary = round(8 * t.trial.pitch_ps / r["dt_ps"])
    endpoint = replace(t.trial, pitches=8).steps
    return dict(
        index=i,
        stage=t.stage,
        case=t.case,
        controller=t.controller,
        first_turn=engine.prefix(sim.trace, ordinary),
        endpoint=engine.prefix(sim.trace, endpoint),
        **r,
    )


def checked(ctx, job, row):
    i, t = job
    _, m, base = ctx
    q = replace(t.trial, pitches=8)
    end = row["endpoint"]
    if (
        i != row["index"]
        or end["steps"] != min(q.steps, row["steps"])
        or len(end["sha256"]) != 64
        or len(bytes.fromhex(end["sha256"])) != 32
        or (not q.cold and row["first_turn"] != end)
        or q.end / q.steps != t.trial.end / t.trial.steps
    ):
        raise ValueError("Changed action or trajectory endpoint")
    engine.check(m, base, t, {k: v for k, v in row.items() if k not in {"index", "endpoint"}})
    return fingerprint(row)


def continuation(test, long):
    def key(r):
        q = r["trial"]
        return r["index"], r["case"], q["cold"], q["load"]

    table = {key(r): r for r in test}
    steps = 0
    for r in long:
        old = table[key(r)]
        if (
            any(old[k] != r[k] for k in ("design", "motor", "first_turn", "endpoint"))
            or dict(old["trial"], pitches=24) != r["trial"]
        ):
            raise ValueError("Changed first turn")
        steps += r["endpoint"]["steps"]
    return dict(count=len(long), steps=steps)


def review(ctx, stage, book):
    lock = previous(stage)
    jobs = list(agenda(ctx, stage, lock))
    rows = book["rows"]
    if (
        book["plan"] != dict(plan(stage, jobs, lock), build=book["plan"]["build"])
        or book["results"] != fingerprint(rows)
        or len({data.path_id(r) for r in rows}) != len(jobs)
    ):
        raise ValueError("Wrong launch table or configuration")
    for job, r in zip(jobs, rows, strict=True):
        checked(ctx, job, r)
    if stage == "duration":
        first = read(ctx, "test")
        if first["plan"]["build"] != book["plan"]["build"] or book["continuation"] != continuation(
            first["rows"], rows
        ):
            raise ValueError("Different solver or continuation")
    return book


def read(ctx, stage):
    return review(ctx, stage, json.loads(gzip.decompress(archive(stage).read_bytes())))


def utility(x):
    """Last axis is warm +, warm -, cold +, cold -."""
    if x.shape[-1] != 4 or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1.01:
        raise ValueError("Invalid credit panel")
    return 0.75 * x.min(axis=-1) + 0.25 * x.mean(axis=-1)


def train(cfg, u):
    spec = cfg["train"]
    q = spec["play"]
    if u.shape != (81, spec["cases"]):
        raise ValueError("Incomplete training panel")
    pairs, p = play.prior_matrix(
        dict(play=dict(pair_size=q["pair_size"], adversary_weight=q["weight"])), spec["cases"]
    )
    matrix = u @ p.T
    a, b, curve = play.solve(matrix, q["rounds"], q["rate"])
    criteria = {"game": a, "mean": u.mean(axis=1)}
    return dict(
        shortlist={
            k: [int(i) for i in np.argsort(-v.round(12), kind="stable")[: q["keep"]]]
            for k, v in criteria.items()
        },
        curve=curve,
        designer=a.tolist(),
        tester=b.tolist(),
        pairs=[list(s) for s in pairs],
        exposure=(b @ p).tolist(),
        mean=criteria["mean"].tolist(),
        worst=matrix.min(axis=1).tolist(),
    )


def choose(ctx, u, lock):
    cfg = ctx[0]
    slots = ids(ctx, "validation", lock)
    v = cfg["validation"]
    if u.shape != (len(slots), v["cases"]):
        raise ValueError("Incomplete validation panel")
    mean = u.mean(axis=1)
    tail = np.sort(u, axis=1)[:, : v["tail"]].mean(axis=1)
    score = 0.5 * (mean + tail)
    winners = {
        k: min(s, key=lambda i: (-round(float(score[slots.index(i)]), 12), i))
        for k, s in lock["shortlist"].items()
    }
    return dict(
        indices=slots,
        mean=mean.tolist(),
        tail=tail.tolist(),
        score=score.tolist(),
        winners=winners,
        roles=roles(ctx, winners),
    )


def fit(ctx, stage, rows):
    cfg = ctx[0]
    lock = previous(stage)
    slots = ids(ctx, stage, lock)
    if stage not in STAGES[:2]:
        raise ValueError("Cannot select on the test")
    panel = np.asarray([r["credit"] for r in rows]).reshape(len(slots), cfg[stage]["cases"], 4)
    u = utility(panel)
    payload = train(cfg, u) if stage == "train" else choose(ctx, u, lock)
    return dict(
        protocol=PIN,
        stage=stage,
        sources=sources(),
        archive=digest(archive(stage)),
        previous=fingerprint(lock),
        **payload,
    )


def analyze(ctx, stage, book, create):
    if stage in STAGES[:2]:
        expected = fit(ctx, stage, book["rows"])
        path = choice_path(stage)
        if create and not path.exists():
            atomic_json(path, expected)
        result = records.read(path)
        if not play.same(expected, result):
            raise ValueError("Changed learned policy")
        print(result.get("roles", result.get("shortlist")), digest(path))
    print(stage, len(book["rows"]), book["results"], digest(archive(stage)))


def run(ctx, stage, jobs, spec, workers, verify):
    token = fingerprint(spec)
    folder = ROOT / stage / token
    print(folder, len(jobs), "launches", sum(t.trial.steps for _, t in jobs), "steps", flush=True)
    if not (workers or verify):
        return
    meta = folder / "plan.json"
    if workers:
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / ".init").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not meta.exists():
                atomic_json(meta, spec)
    if records.read(meta) != spec or (verify and len(list(folder.glob("*.json"))) != len(jobs) + 1):
        raise ValueError("Changed plan, missing or extra records")
    support = shafts.load()
    if workers:
        motor.library()

    def launch(pair):
        i, job = pair
        path = folder / f"{i:05d}.json"
        if not verify and not path.exists():
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return None
                if not path.exists():
                    r = measure(ctx, job, support)
                    atomic_json(path, dict(context=token, row=r, sha256=checked(ctx, job, r)))
        output = records.read(path)
        if output["context"] != token or output["sha256"] != checked(ctx, job, output["row"]):
            raise ValueError("Mismatched row or context")
        return output["row"]

    rows = []
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for r in pool.map(launch, enumerate(jobs)):
            if r is not None:
                rows.append(r)
                if len(rows) % 32 == 0:
                    print(len(rows), "of", len(jobs), "checked here", flush=True)
    if verify:
        out = dict(plan=spec, rows=rows, results=fingerprint(rows))
        if stage == "duration":
            out["continuation"] = continuation(read(ctx, "test")["rows"], rows)
        review(ctx, stage, out)
        path = archive(stage)
        if not path.exists():
            records.put(path, out)
        if read(ctx, stage) != out:
            raise ValueError("Changed archive")
        analyze(ctx, stage, out, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--workers", type=int, choices=range(1, 9))
    group.add_argument("--verify", action="store_true")
    group.add_argument("--read", action="store_true")
    a = p.parse_args()
    ctx = settings()
    if a.read:
        analyze(ctx, a.stage, read(ctx, a.stage), False)
        return
    lock = previous(a.stage)
    jobs = list(agenda(ctx, a.stage, lock))
    spec = dict(plan(a.stage, jobs, lock), build=records.build())
    run(ctx, a.stage, jobs, spec, a.workers, a.verify)


if __name__ == "__main__":
    main()
