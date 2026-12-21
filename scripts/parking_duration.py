"""Extend every paired reverse start to 96 pitches at 5 and 2.5 fs."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import parked_drive as study
import parking_results as scoring

from atompile.fetch import digest

RUNS = Path("runs/parked-duration")
CONFIG = Path("configs/parked-duration.json")
read = study.base.read
save = study.base.drive.store
fingerprint = study.fingerprint


def design(reports):
    spec = read(CONFIG)
    if spec["previous"] != digest(reports / scoring.REPORT):
        raise ValueError("Different one-turn study")
    info = scoring.verify(reports)
    with gzip.open(reports / scoring.ARCHIVE, "rt") as f:
        prior = json.load(f)
    cfg = study.settings()
    if (
        info["through"] != "duration"
        or spec["phase"] != "test"
        or spec["dt_ps"] != cfg["test"]["dt_ps"]
        or spec["pitches"] != cfg["duration"]["pitches"]
        or info["selection"]["angle"] != cfg["cases"]["quarter"]
    ):
        raise ValueError("Unexpected study or settings")
    cfg["test"]["pitches"] = spec["pitches"]
    jobs, plan = study.plan(cfg, "test", info["selection"])
    plan.update(extension=digest(CONFIG), parent=spec["previous"], program=digest(Path(__file__)))
    wanted = {fingerprint(j.contract()): j for j in jobs}
    prior_stage = prior["duration"]
    keep = {}
    for r in prior_stage["rows"]:
        if r["run"]["dt_ps"] not in spec["dt_ps"]:
            continue
        key = fingerprint({k: r[k] for k in jobs[0].contract()})
        study.check(wanted[key], r)
        keep[key] = r
    if len(wanted) != 128 or len(keep) != 16:
        raise ValueError("Unexpected expanded schedule")
    return jobs, cfg, plan, prior, keep


def check_pair(job, earlier, row):
    study.check(job, row)
    study.base.audit.peaks(row)
    for key in ("initial_contact_ev", "first_pitch_progress", "contact_check"):
        if earlier.get(key) != row.get(key):
            raise ValueError("The initial motion changed")
    if earlier["run"]["pitches"] != 32 or row["run"]["pitches"] != 96:
        raise ValueError("Unexpected duration")


def verify(data, design):
    jobs, cfg, plan, prior, keep = design
    meta = data["plan"]
    if any(meta[k] != v for k, v in plan.items()) or any(
        meta[k] != prior["duration"]["plan"][k] for k in ("sources", "binary", "simulator")
    ):
        raise ValueError("Changed implementation")
    rows = study.verified(cfg, "test", prior["selection"], data)
    for j, r, before in zip(jobs, rows, prior["test"]["rows"], strict=True):
        check_pair(j, before, r)
        if keep.get(fingerprint(j.contract()), r) != r:
            raise ValueError("Lost previous reading")
    return rows


def run(a):
    design_data = design(a.reports)
    jobs, cfg, plan, prior, keep = design_data
    meta = dict(**plan, **study.base.drive.context(cfg), binary=digest(study.fb.motor.LIBRARY))
    if any(meta[k] != prior["duration"]["plan"][k] for k in ("sources", "binary", "simulator")):
        raise ValueError("Run with the original physical engine")
    stamp = fingerprint(meta)
    folder = a.out / stamp
    print(stamp, len(jobs), "runs", len(keep), "from the first check", flush=True)
    if a.plan:
        return
    save(folder / "plan.json", meta)
    bench = study.base.drive.fw.Bench(a.snapshot, cfg["snapshot"])

    def one(pair):
        j, earlier = pair
        key = fingerprint(j.contract())
        if key in keep:
            row = keep[key]
        else:
            path = folder / (key + ".json")
            if not path.exists():
                if a.verify:
                    raise FileNotFoundError(path)
                r = study.measure(bench, j)
                check_pair(j, earlier, r)
                save(path, dict(id=stamp, row=r, sha256=fingerprint(r)))
            doc = read(path)
            row = doc["row"]
            if doc["id"] != stamp or doc["sha256"] != fingerprint(row):
                raise ValueError("Changed observation")
        check_pair(j, earlier, row)
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        seq = zip(jobs, prior["test"]["rows"], strict=True)
        for i, row in enumerate(pool.map(one, seq), 1):
            rows.append(row)
            if i % 4 == 0:
                print(i, "of", len(jobs), "verified", flush=True)
    data = dict(id=stamp, plan=meta, rows=rows, sha256=fingerprint(rows))
    verify(data, design_data)
    save(a.out / "extended.json", data)
    print(data["sha256"], sum(r["run"]["steps"] for r in rows), "steps", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=RUNS)
    p.add_argument("--snapshot", type=Path, default=study.fb.SNAPSHOT)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Use a separate output folder")
    run(a)
