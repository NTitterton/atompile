"""Select, load and check each matched pair and each admissible control."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from nanollm.workshop import balanced_rim as b

if __package__:
    from . import check_small_rim as audit
else:
    import check_small_rim as audit

cycle = audit.experiment
rig = cycle.rig
FILES = {"plan": b.PLAN, "measure": b.LOADS, "audit": b.AUDIT, "grade": b.RESULT}


def inputs(args):
    plan, fleet = b.restore(args.plan)
    cfg, _ = rig.inputs()
    if b.digest(Path(rig.__file__)) != cycle.solver.old.SOLVER:
        raise ValueError("Use the pinned solver")
    drawings = {
        uid: dict(key="updated-240317", atoms=row["atoms"], follower=row["follower"])
        for uid, row in plan["finalists"].items()
    }
    header = dict(
        version="balanced-rim-static-1",
        plan=args.plan,
        rules=b.PIN,
        solver=rig.header(cycle.LIBRARY),
        drawings=drawings,
        script=b.digest(Path(__file__)),
        cycle=b.digest(Path(cycle.solver.__file__)),
    )
    return cfg, plan, fleet, header


def measure(args, cfg, fleet, header):
    rig.accessible(args.root, args.verify, args.state_reserve_gb)
    b.d.f.budget(args.root, args.state_reserve_gb, len(fleet) * 5_500_000)
    drawings = header["drawings"]
    requests = [(args, cfg, uid, row, fleet[uid]) for uid, row in drawings.items()]
    trials = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for uid, trial in zip(drawings, pool.map(cycle.worker, requests), strict=True):
            trials[uid] = trial
            print(
                "verified" if args.verify else "recorded",
                len(trials),
                "of",
                len(requests),
                flush=True,
            )
    note = cycle.report(cfg, header, trials)
    cycle.store(b.LOADS, b.TRACES, note, trials, args.verify)
    return note


def compare(args, note, trials, measured):
    proof = audit.report(note, trials, measured, args.loads)
    return dict(
        version="balanced-rim-audit-1",
        rules=b.PIN,
        plan=args.plan,
        loads=args.loads,
        script=b.digest(Path(__file__)),
        comparison=proof,
    )


def run(args):
    if args.phase == "plan":
        plan, rows = b.plan(args.workers)
        raw = b.c.encode(rows)
        if len(raw) > b.LIMIT:
            raise ValueError("Excessive selection archive")
        if not args.verify:
            rig.save(b.CUTS, gzip.compress(raw, mtime=0))
        if cycle.read(b.CUTS) != rows:
            raise ValueError("Different cuts or scores")
        return plan
    cfg, plan, fleet, header = inputs(args)
    if args.phase in ("measure", "audit") and b.digest(args.library) != cycle.LIBRARY:
        raise ValueError("Changed LAMMPS build")
    if args.phase == "measure":
        return measure(args, cfg, fleet, header)
    note = b.checked(b.LOADS, args.loads)
    trials = cycle.read(b.TRACES)
    if b.c.encode(note) != b.c.encode(cycle.report(cfg, header, trials)):
        raise ValueError("Changed readings or grades")
    if args.phase == "audit":
        if (
            args.root.is_symlink()
            or not args.root.is_dir()
            or {k.name for k in args.root.iterdir()} != set(fleet)
        ):
            raise ValueError("Different state inventory")
        engine = rig.Simulator.local()
        measured = {}
        for uid, desc in note["drawings"].items():
            measured[uid] = audit.frames(
                args, engine, uid, desc, fleet[uid], trials[uid]["readings"]
            )
            print("checked", len(measured), "of", len(fleet), flush=True)
        return compare(args, note, trials, measured)
    proof = b.checked(b.AUDIT, args.audit)
    if b.c.encode(proof) != b.c.encode(
        compare(args, note, trials, proof["comparison"]["drawings"])
    ):
        raise ValueError("Changed state verification")
    return dict(
        version="balanced-rim-result-1",
        rules=b.PIN,
        plan=args.plan,
        loads=args.loads,
        audit=args.audit,
        **b.results.scores(b.settings(), plan, note["judgments"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=FILES)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--root", type=Path, default=Path("runs/balanced-rim"))
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--state-reserve-gb", type=float, default=10)
    for k in ("plan", "loads", "audit"):
        p.add_argument("--" + k)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    index = list(FILES).index(args.phase)
    if any(
        (k < index) != bool(value) for k, value in enumerate([args.plan, args.loads, args.audit])
    ):
        p.error("Supply just the hashes of the earlier stages")
    out = FILES[args.phase]
    other = {"plan": [b.CUTS], "measure": [b.TRACES]}.get(args.phase, [])
    if any(q.is_symlink() or q.exists() != args.verify for q in (out, *other)):
        p.error("Record new outputs or verify all previous files")
    rig.f.budget(out.parent, args.reserve_gb, 2 * b.LIMIT)
    note = run(args)
    if args.phase != "measure":
        rig.save(out, (json.dumps(note, indent=2, allow_nan=False) + "\n").encode())
    print(out, b.digest(out))


if __name__ == "__main__":
    main()
