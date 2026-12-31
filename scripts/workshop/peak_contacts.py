"""Match the rigid reaction and compare two flexible bodies at each of 128 peaks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import peak_contacts as rules
from atompile.fetch import digest
from nanollm.workshop import peak_contacts as work

if __package__:
    from . import gallery_alignment as replay
else:
    import gallery_alignment as replay

study = replay.study
f, encode, store, op = study.f, study.encode, study.store, study.op
RULE = Path("configs/peak-contacts.json")
CONTROL = Path("reports/peak-control.json")
PLAN = Path("reports/peak-contact-plan.json")
REPORT = Path("reports/peak-contacts.json")
RAW = Path("reports/peak-contacts.json.gz")
STAGES = ("measure", "repeat")
LIMIT = 10_000_000
ROW_LIMIT = 30_000
STATE_LIMIT = 820_000
WORK = None


def inputs():
    cfg = op.cycles.s.validate(RULE, rules.PIN)
    rules.validate(cfg)
    if any(Path(p).is_symlink() or digest(Path(p)) != h for p, h in cfg["sources"].items()):
        raise ValueError("Changed reference source")
    meta = dict(
        version=cfg["version"],
        rules=rules.PIN,
        runner=digest(Path(__file__)),
        scoring=digest(Path(rules.__file__)),
        solver=digest(Path(work.__file__)),
    )
    return cfg, meta


def control(args):
    cfg, meta = inputs()
    sim = work.configure(cfg, args.library)
    row = work.control(sim, args.library)
    result = dict(**meta, engine=cfg["engine"], control=row)
    if args.mode == "control":
        f.budget(CONTROL.parent, args.output_reserve_gb, 50000)
    op.write_once(CONTROL, encode(result), args.mode != "control")
    print(
        digest(CONTROL),
        rules.support(row["start"]),
        rules.support(row["final"]),
        row["differences"],
        flush=True,
    )


def prepare(report, calibration):
    cfg, meta = inputs()
    reference = op.cycles.s.validate(CONTROL, calibration)
    if any(meta[k] != reference[k] for k in meta) or rules.grade(reference["control"]):
        raise ValueError("Changed calibration")
    base, machines, _, _, groups = replay.panel(report, False)
    peaks = []
    for name, j, d, setting in rules.launches():
        event = rules.event(name, j, d, setting, groups[name, j, rules.FINE, d][setting])
        for target in rules.NAMES:
            frame = work.body(machines.meshes[target], event)
            x = frame.positions(frame.zeros())
            contact = work.check.interface(
                np.concatenate((frame.driver.z, frame.follower.z)), x, frame.n, frame.axis
            )
            rules.rigid_consistency(event, contact)
        peaks.append(event)
    plan = dict(
        **meta, source=report, calibration=calibration, drawings=base["drawings"], peaks=peaks
    )
    return cfg, plan, {k: machines.meshes[k] for k in rules.NAMES}


def paths(root, stage, i):
    if stage not in STAGES or type(i) is not int or not 0 <= i < 256:
        raise ValueError("Unexpected task")
    return root / stage / f"{i:03}.json.gz", root / "states" / f"{i:03}.bin"


def saved(root, stage, i, key, pin, meshes, event):
    report, block = paths(root, stage, i)
    doc = store.read(report, ROW_LIMIT)
    if set(doc) != {"plan", "phase", "row"} or doc["phase"] != stage or doc["plan"] != pin:
        raise ValueError("Different study")
    row = doc["row"]
    if row["key"] != list(key) or row["event"] != rules.stamp(event):
        raise ValueError("Unmatched peak")
    raw = None
    if row["state"]:
        if block.is_symlink() or block.stat().st_size > STATE_LIMIT:
            raise ValueError("Invalid final state file")
        raw = block.read_bytes()
        rules.rigid_consistency(event, row["start"]["contact"])
    elif block.is_symlink() or block.exists():
        raise ValueError("Unexpected state after stop")
    frame = work.body(meshes[key[-1]], event)
    work.recover(frame, row, raw)
    return row


def initialize(args, cfg, meshes):
    global WORK
    sim = work.configure(cfg, args.library)
    WORK = args, meshes, sim


def visit(item):
    i, event, key = item
    args, meshes, sim = WORK
    root, stage, pin = args.root, args.mode, args.plan
    report, block = paths(root, stage, i)
    again = stage == STAGES[1]
    previous = saved(root, STAGES[0], i, key, pin, meshes, event) if again else None
    if not report.exists():
        f.budget(root, args.reserve_gb, 12_000_000)
        row, raw = work.measure(sim, args.library, meshes, event, key[-1])
        if raw is not None:
            if len(raw) > STATE_LIMIT:
                raise ValueError("Oversized state")
            op.write_once(block, raw, again)
        if again and encode(row) != encode(previous):
            raise ValueError(f"Changed fixed-hub measurement at case {i}")
        store.save(report, dict(plan=pin, phase=stage, row=row), ROW_LIMIT)
    current = saved(root, stage, i, key, pin, meshes, event)
    if again and encode(current) != encode(previous):
        raise ValueError("Repeat diverged from initial state")
    return i, current["stop"] is None, not current["flags"]


def jobs(plan):
    return [(i, plan["peaks"][i // 2], key) for i, key in enumerate(rules.poses())]


def execute(args, cfg, plan, meshes):
    folder = args.root
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Unexpected run directory")
    for k in (args.mode, "states"):
        (folder / k).mkdir(mode=0o700, exist_ok=True)
        if (folder / k).is_symlink():
            raise ValueError("Unexpected study path")
    tasks = jobs(plan)
    if args.mode == STAGES[1]:
        tasks.reverse()
    else:
        if (folder / STAGES[1]).exists():
            raise ValueError("Cannot add measurements after repeat")
    missing = sum(not paths(folder, args.mode, i)[1].exists() for i, _, _ in tasks)
    f.budget(folder, args.reserve_gb, missing * STATE_LIMIT + 32_000_000)
    work.configure(cfg, args.library)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(args, cfg, meshes),
    ) as pool:
        completed = valid = 0
        for count, (_, ok, good) in enumerate(pool.map(visit, tasks), 1):
            completed += ok
            valid += good
            if count % 4 == 0:
                print(
                    args.mode,
                    count,
                    "of",
                    len(tasks),
                    "completed",
                    completed,
                    "valid",
                    valid,
                    flush=True,
                )


def collect(root, pin, plan, meshes):
    if root.is_symlink() or {p.name for p in root.iterdir()} != {*STAGES, "states"}:
        raise ValueError("Expected both traversals")
    for label in (*STAGES, "states"):
        if (root / label).is_symlink():
            raise ValueError("Invalid study folder")
    groups = []
    blocks = set()
    for i, event, key in jobs(plan):
        first, second = [saved(root, stage, i, key, pin, meshes, event) for stage in STAGES]
        if encode(first) != encode(second):
            raise ValueError("Numerically different repeat")
        if first["state"]:
            blocks.add(paths(root, STAGES[0], i)[1])
        groups.append(first)
    for stage in STAGES:
        if set((root / stage).iterdir()) != {paths(root, stage, i)[0] for i in range(256)}:
            raise ValueError("Changed record set")
    if set((root / "states").iterdir()) != blocks:
        raise ValueError("Changed coordinate set")
    return groups


def archive(args, plan, meshes):
    create = args.mode == "record"
    rows = (
        store.read(RAW, LIMIT)
        if args.mode == "check"
        else collect(args.root, args.plan, plan, meshes)
    )
    result = rules.score(plan["peaks"], rows)
    if create:
        f.budget(REPORT.parent, args.output_reserve_gb, 2 * LIMIT)
        store.save(RAW, rows, LIMIT)
    if args.mode != "check" and encode(store.read(RAW, LIMIT)) != encode(rows):
        raise ValueError("Changed pose archive")
    data = dict(
        version=plan["version"],
        plan=args.plan,
        payload=rules.stamp(rows),
        archive=digest(RAW),
        traversals=2,
        **result,
    )
    op.write_once(REPORT, encode(data), not create)
    print("Fixed poses", digest(REPORT), result["valid"], result["reasons"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=("control", "confirm", "plan", "validate", *STAGES, "record", "verify", "check"),
    )
    p.add_argument("--library", type=Path, default=work.engine.SHARED)
    p.add_argument("--root", type=Path, default=Path("runs/peak-contacts"))
    p.add_argument("--report")
    p.add_argument("--calibration")
    p.add_argument("--plan")
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 13))
    args = p.parse_args()
    if args.mode in ("control", "confirm"):
        control(args)
        return
    if not args.report or not args.calibration:
        p.error("Supply SHA-256 values for the alignment study and calibration")
    cfg, plan, meshes = prepare(args.report, args.calibration)
    if args.mode == "plan":
        f.budget(PLAN.parent, args.output_reserve_gb, 400000)
    op.write_once(PLAN, encode(plan), args.mode != "plan")
    if args.mode in ("plan", "validate"):
        print("Peaks", len(plan["peaks"]), digest(PLAN), flush=True)
        return
    if not args.plan or digest(PLAN) != args.plan:
        p.error("Expected published peak list")
    if args.mode in STAGES:
        execute(args, cfg, plan, meshes)
    else:
        archive(args, plan, meshes)


if __name__ == "__main__":
    main()
