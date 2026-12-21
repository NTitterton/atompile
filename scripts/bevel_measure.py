"""Run or verify the predeclared bevel schedules with resumable per-launch records."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import contact, dynamics, geometry, service, shafts, study
from nanollm.gears.tournament import fingerprint

REPORTS = Path("reports")
RUNS = Path("runs/bevel")


def read(path):
    return json.loads(path.read_bytes())


def sources():
    modules = (geometry, contact, dynamics, shafts, service, study)
    return {
        p.name: digest(p)
        for p in [Path(__file__), contact.SOURCE, *(Path(m.__file__) for m in modules)]
    }


def previous(stage):
    if stage in ("training", "diagnostic"):
        return None
    tag = "shortlist" if stage == "validation" else "selection"
    p = REPORTS / f"bevel-{tag}.json"
    data = read(p)
    if data["script"] != digest(Path("scripts/bevel_play.py")):
        raise ValueError("Different game")
    return data


def plan(cfg, stage, decision):
    jobs = list(study.jobs(cfg, stage, decision))
    return jobs, dict(
        stage=stage,
        protocol=study.PIN,
        control=sources(),
        decision=fingerprint(decision),
        launches=len(jobs),
        scores=sum(len(k.indices) for k in jobs),
        roles=study.choices(cfg, stage, decision),
        order=fingerprint([j.contract() for j in jobs]),
    )


def build():
    return dict(
        machine=platform.machine(),
        os=platform.system(),
        python=sys.version.split()[0],
        cc=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
        numpy=np.__version__,
        flags=list(contact.OPTIONS),
    )


def folder(stage, spec, base):
    return base / stage / fingerprint(spec)


def put(path, data):
    content = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    buf = gzip.compress(content, compresslevel=6, mtime=0)
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    tmp.write_bytes(buf)
    tmp.replace(path)


def get(item, job, context, cfg):
    row = json.loads(gzip.decompress(item.read_bytes()))
    if (
        row["context"] != context
        or row["launch"] != job.contract()
        or row["answers"] != study.reviewed(job, row["rows"], cfg)
    ):
        raise ValueError("Changed launch or summary")
    return row["rows"]


def stream(cfg, jobs, root, context):
    for i, job in enumerate(jobs):
        yield from get(root / f"{i:05}.json.gz", job, context, cfg)


def run(a):
    cfg = study.settings()
    decision = previous(a.stage)
    jobs, meta = plan(cfg, a.stage, decision)
    spec = dict(**meta, build=build())
    context = fingerprint(spec)
    root = folder(a.stage, spec, a.runs)
    print(root, len(jobs), "trajectories", spec["scores"], "scores", flush=True)
    if not (a.measure or a.verify):
        return
    if a.measure:
        root.mkdir(parents=True, exist_ok=True)
        with (root / "startup.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if not (root / "plan.json").exists():
                atomic_json(root / "plan.json", spec)
    if read(root / "plan.json") != spec:
        raise ValueError("Different execution plan")
    if a.verify:
        table = list(stream(cfg, jobs, root, context))
        names = {p.name for p in root.glob("*.json.gz")}
        if len(names) != len(jobs) or len(table) != spec["scores"]:
            raise ValueError("Missing or extra measurements")
        receipt = dict(context=context, plan=spec, results=fingerprint(table))
        path = REPORTS / f"bevel-{a.stage}.json"
        if not path.exists():
            atomic_json(path, receipt)
        if read(path) != receipt:
            raise ValueError("Changed launch archive")
        print("verified", len(table), digest(path))
        return
    support = shafts.load()
    geometry.assembly()
    contact.library()

    def worker(i):
        job = jobs[i]
        item = root / f"{i:05}.json.gz"
        with (root / f"{i:05}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            if not item.exists():
                rows = study.simulate(job, cfg, support)
                record = dict(
                    context=context,
                    launch=job.contract(),
                    answers=study.reviewed(job, rows, cfg),
                    rows=rows,
                )
                put(item, record)
                print(i + 1, len(rows), rows[0]["steps"], flush=True)
            get(item, job, context, cfg)

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(worker, range(len(jobs))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=study.STAGES)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    p.add_argument("--runs", type=Path, default=RUNS)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--measure", action="store_true")
    group.add_argument("--verify", action="store_true")
    run(p.parse_args())
