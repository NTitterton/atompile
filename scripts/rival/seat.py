"""Place the Rivals choices under a static load with deformable teeth."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import loading as exp

OUT = Path("reports/static-load-plan.json")
PILOT = Path("reports/static-load-pilot.json")
AUDIT = Path("reports/static-load-replay.json")


def read(p):
    return json.loads(p.read_bytes())


def array_name(folder):
    return folder / "atoms.npz"


def write(folder, key, args, body, values):
    if folder.exists():
        raise ValueError("Use a new result slot")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        d = Path(temp) / "ready"
        d.mkdir()
        np.savez_compressed(array_name(d), **values)
        record = dict(
            key=key,
            build=exp.host(),
            task=exp.location(args),
            receipt=body,
            raw=digest(array_name(d)),
            content=fingerprint(body),
        )
        atomic_json(d / "record.json", record)
        os.rename(d, folder)


def collect(folder, key, args, *, verify_host=False):
    record = read(folder / "record.json")
    if record["key"] != key or record["task"] != exp.location(args):
        raise ValueError("Different schedule or build")
    if (
        digest(array_name(folder)) != record["raw"]
        or fingerprint(record["receipt"]) != record["content"]
    ):
        raise ValueError("Changed measurements or arrays")
    if verify_host and record["build"] != exp.host():
        raise ValueError("Different host on resume")
    with np.load(array_name(folder), allow_pickle=False) as store:
        arrays = dict(store)
    frame = exp.audit(args, record["receipt"], arrays)
    return record, frame, arrays


def measure(root, i, key, args, reserve):
    folder = root / f"trial-{i:04}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{i:04}.lock").open("a") as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not folder.exists():
            if shutil.disk_usage(root).free < reserve * 1.0e9 + 30.0e6:
                raise ValueError("Insufficient reserve")
            result, arrays = exp.calculate(args)
            write(folder, key, args, result, arrays)
        row, _, _ = collect(folder, key, args, verify_host=True)
        print(i, row["receipt"]["result"]["status"], row["receipt"]["result"]["failed"], flush=True)


def demo(root, recheck, report=PILOT):
    folder = root / "pilot"
    args = exp.opening()
    key = fingerprint(dict(diagnostic=exp.identity()))
    if not folder.exists() and not recheck:
        result, values = exp.calculate(args)
        write(folder, key, args, result, values)
    record, frame, arrays = collect(folder, key, args)
    errors = exp.reevaluate(frame, arrays)
    if recheck:
        if record != read(report):
            raise ValueError("Pilot measurement differs")
    else:
        save(report, record)
    print(report, digest(report), errors)


def prepared(sha):
    measured = exp.plan(sha)
    if read(OUT) != measured:
        raise ValueError("Changed static load schedule")
    return measured


def tasks(plan):
    data = plan["study"]
    key = fingerprint(plan)
    for i, job in enumerate(data["jobs"]):
        yield i, key, exp.arguments(data, job)


def all_rows(root, plan, *, replay=False):
    hosts = {}
    rows = []
    for i, key, args in tasks(plan):
        row, frame, arrays = collect(root / f"trial-{i:04}", key, args)
        stamp = fingerprint(row["build"])
        hosts[stamp] = row["build"]
        proof = exp.reevaluate(frame, arrays) if replay else None
        rows.append(
            dict(
                index=i,
                from_build=stamp,
                run=fingerprint(row),
                stats=row["receipt"]["result"],
                replay=proof,
            )
        )
        if (i + 1) % 10 == 0:
            print(i + 1, "checked", flush=True)
    if len(list(root.glob("trial-*"))) != len(rows):
        raise ValueError("Unexpected trial directory")
    return hosts, rows


def audit(root, plan, replay, path=AUDIT):
    hosts, rows = all_rows(root, plan, replay=replay)
    report = dict(schedule=fingerprint(plan), origins=hosts, records=[v["run"] for v in rows])
    if replay:
        report.update(auditor=exp.host(), checks=[v["replay"] for v in rows])
        save(path, report)
    else:
        old = read(path)
        if old != (report | {k: old[k] for k in ("auditor", "checks")}):
            raise ValueError("Replays do not match the observations")
        checks = old["checks"]
        for one, row in zip(checks, rows, strict=True):
            if (one is None) != (row["stats"]["status"] != "measured"):
                raise ValueError("Convergence or replay membership differs")
            if one is not None and not (
                0 <= one["energy_ev"] < 1.0e-5
                and 0 <= one["force_ev_a"] < 1.0e-5
                and 0 <= one["moment_pn_nm"] < 1.0e-3
            ):
                raise ValueError("Endpoint check failed")
    print(path, digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "plan", "run", "replay", "verify"))
    parser.add_argument("--sha256", help="Published Rivals selection digest")
    parser.add_argument("--root", type=Path, default=exp.DATA)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--report", type=Path, help="Pilot or replay JSON to write or verify")
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if not 0 <= args.reserve_gb <= 1.0e5:
        parser.error("Expected a disk reserve in decimal GB")
    if args.stage != "run" and (args.offset or args.stop is not None):
        parser.error("Only the run stage can operate on a subset")
    if args.stage == "pilot":
        demo(args.root, args.recheck, args.report or PILOT)
        return
    if args.report and args.stage in ("run", "plan"):
        parser.error("Use --report with pilot, replay or verify")
    if args.recheck or not args.sha256:
        parser.error("Supply the Rivals selection digest. Use --recheck for pilot only.")
    if args.stage == "plan":
        plan = exp.plan(args.sha256)
        save(OUT, plan)
        print(OUT, digest(OUT), len(plan["study"]["jobs"]), "jobs")
        return
    plan = prepared(args.sha256)
    if args.stage == "run":
        n = len(plan["study"]["jobs"])
        stop = n if args.stop is None else args.stop
        if not 0 <= args.offset < stop <= n:
            parser.error("Invalid subset")
        for i, key, task in tasks(plan):
            if args.offset <= i < stop:
                measure(args.root, i, key, task, args.reserve_gb)
    else:
        audit(args.root, plan, args.stage == "replay", args.report or AUDIT)


if __name__ == "__main__":
    main()
