"""Check an independent CPU force calculation, then evaluate frozen Bevel Flex coordinates."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import forcecheck as fc
from nanollm.bevel import geometry
from nanollm.gears.tournament import fingerprint


def check_report(path):
    check = json.loads(path.read_text())
    cfg = fc.settings()["checks"]
    fields = {k for k in cfg if k.startswith("max_")}
    results = check["measurements"]
    if (
        check["failed"]
        or check["state"]["state_id"] != cfg["cold_id"]
        or check["source"]["protocol"] != fc.PIN
        or fields != set(results)
        or any(not 0 <= value <= cfg[k] for k, value in results.items())
    ):
        raise ValueError("Missing or failed verification")
    return check["source"]


def save(path, info, run_id, energy, force, charge):
    fc.validate(energy, force, charge)
    temp = path.with_suffix(f".{os.getpid()}.partial")
    with temp.open("xb") as stream:
        np.savez(
            stream,
            run=run_id,
            state=info["state_id"],
            source=info["array_sha256"],
            energy=energy,
            force=force,
            charge=charge,
            sha256=fc.array_hash(energy, force, charge),
        )
    temp.replace(path)


def identity(check):
    source = check_report(check)
    return dict(engine=source, calibration=digest(check), provider=digest(Path(__file__)))


def run(db, check, root, *, limit=None, verify=False, reserve=0):
    recipe = identity(check)
    cfg = fc.settings()
    if not verify:
        from nanollm.bevel import force_cpu

        if recipe["engine"] != force_cpu.provenance():
            raise ValueError("Run the checks again for this build")
        root.mkdir(parents=True, exist_ok=True)
        with (root / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (root / "run.json").exists():
                atomic_json(root / "run.json", recipe)
    if json.loads((root / "run.json").read_text()) != recipe:
        raise ValueError("Another study or force implementation")
    run_id = fingerprint(recipe)
    model = None
    written, rows, flagged = 0, {}, []
    for frame in fc.frames(db):
        key = frame.info["state_id"]
        path = root / (key + ".npz")
        if key in rows:
            raise ValueError("Repeated state")
        if not path.exists() and not verify:
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists():
                    if limit is not None and written == limit:
                        break
                    if shutil.disk_usage(root).free < reserve + 1_000_000_000:
                        raise ValueError("Need 1 GB for predictions above the disk reserve")
                    if model is None:
                        model = force_cpu.Predictor()
                    e, f, q = model(frame.positions.copy(), geometry.assembly().numbers)
                    save(path, frame.info, run_id, e, f, q)
                    written += 1
        e, f, q = fc.load(path, frame.info, run_id)
        rows[key] = fc.array_hash(e, f, q)
        if fc.imbalance(f) > cfg["checks"]["max_imbalance_nn"]:
            flagged.append(key)
        if len(rows) % 5 == 0:
            print(len(rows), "checked", written, "new", len(flagged), "flagged", flush=True)
    expected = cfg["source"]["states_with_forces"]
    if limit is None and (
        len(rows) != expected or {p.stem for p in root.glob("*.npz")} != set(rows)
    ):
        raise ValueError("Missing or unexpected prediction")
    receipt = dict(run=run_id, states=len(rows), outputs=fingerprint(rows), imbalance_flags=flagged)
    path = root / "receipt.json"
    if verify or path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError("Changed predictions")
    elif limit is None:
        atomic_json(path, receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "measure", "verify"))
    parser.add_argument("--data", type=Path, default=fc.DATA)
    parser.add_argument("--check", type=Path, default=fc.CALIBRATION)
    parser.add_argument("--root", type=Path, default=fc.RUNS)
    parser.add_argument("--limit", type=int, help="Stop after this many new predictions")
    parser.add_argument(
        "--reserve-gb", type=int, default=0, help="Keep at least this many decimal GB free"
    )
    args = parser.parse_args()
    if args.reserve_gb < 0:
        parser.error("Use a nonnegative reserve")
    if args.limit is not None and (args.limit < 1 or args.action != "measure"):
        parser.error("Use a positive limit for measurement only")
    db = fc.inputs(args.data)
    if args.action == "calibrate":
        from nanollm.bevel import force_cpu

        if args.check.exists() or args.check.is_symlink():
            raise FileExistsError("Choose a new --check for local verification")
        result = force_cpu.calibration(force_cpu.Predictor(), db)
        atomic_json(args.check, result)
        check_report(args.check)
    else:
        run(
            db,
            args.check,
            args.root,
            limit=args.limit,
            verify=args.action == "verify",
            reserve=args.reserve_gb * 1_000_000_000,
        )


if __name__ == "__main__":
    main()
