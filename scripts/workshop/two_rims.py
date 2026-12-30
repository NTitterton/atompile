"""Measure and double check every geometrically eligible two-rim comparison."""

from __future__ import annotations

import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import two_rims as t

if __package__:
    from . import paired_chains as earlier
else:
    import paired_chains as earlier

m = earlier.m
rig, c, fields, read = m.rig, m.c, m.fields, m.read
PLAN, RAW, AUDIT, RESULT = t.PLAN, t.RAW, t.AUDIT, t.RESULT


def prepare(pin=None):
    cfg, _ = rig.inputs()
    spec, plan, parts, known = t.plan(cfg)
    plan.update(runner=digest(Path(__file__)), library=m.reference.LIBRARY)
    if pin is not None and (PLAN.is_symlink() or digest(PLAN) != pin or t.d.read(PLAN) != plan):
        raise ValueError("Unsealed dual comparison")
    return cfg, spec, plan, parts, known


def control(trial, previous):
    if previous is not None and c.encode(trial) != c.encode(previous):
        raise ValueError("Changed control cycle")
    return trial if previous is None else previous


def validate(folder, plan, trial, field, name, part, prior):
    # The original seven-drawing study assumed every AIREBO result was known.
    # Fresh small combinations only have to reproduce their own first run.
    ref = control(trial, prior)
    m.validate(folder, plan, trial, field, name, part, ref)
    return dict(plan=plan, sha256=digest(folder / "cycle.json"))


def run_one(job):
    args, cfg, key, part, prior = job
    field, name = key
    folder = args.root / (field + "." + name)
    trial = m.solve(args, cfg, field, name, part, folder)
    proof = validate(folder, args.plan, trial, field, name, part, prior)
    t.score.q.describe(cfg, trial)
    if args.phase == "repeat":
        rig.save(args.root / (folder.name + ".verified"), c.encode(proof))
    return key


def collect(args, plan, parts, known):
    trials = {k: {} for k in t.score.FIELDS}
    records = {}
    files = set()
    for field, name in plan["order"]:
        label = field + "." + name
        part = parts[name]
        folder = args.root / label
        saved = read(folder, "cycle.json")["trial"]
        proof = validate(folder, args.plan, saved, field, name, part, known.get((field, name)))
        marker = label + ".verified"
        if read(args.root, marker) != proof:
            raise ValueError("Missing repeated observation")
        files.update((label, marker))
        trials[field][name] = saved
        records[label] = m.proof(args, part, field, folder, saved)
        print("audited", len(records), "of", len(plan["order"]), flush=True)
    if files != {p.name for p in args.root.iterdir()}:
        raise ValueError("Unexpected records")
    return trials, dict(plan=args.plan, summary=fields.summarize(records), records=records)


def summary(pin, cfg, spec, plan, parts, known, trials, audit):
    if (
        audit["plan"] != pin
        or fields.summarize(audit["records"]) != audit["summary"]
        or set(audit["records"]) != {a + "." + b for a, b in plan["order"]}
    ):
        raise ValueError("Different audit")
    for field, name in plan["order"]:
        record = trials[field][name]
        control(record, known.get((field, name)))
        earlier.verify_trial(parts[name], record, audit["records"][field + "." + name])
    result = t.score.score(cfg, spec, plan, trials)
    if result["states"] != audit["summary"]["points"]:
        raise ValueError("Wrong number of measurements")
    return dict(version="two-rims-1", plan=pin, trials=digest(RAW), audit=digest(AUDIT), **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "measure", "repeat", "pack", "check"))
    p.add_argument("--root", type=Path, default=Path("runs/two-rims"))
    p.add_argument("--plan")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument(
        "--parameters", type=Path, default=Path("lammps-stable_22Jul2025_update3/potentials")
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=46)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if (args.phase != "plan") != bool(args.plan) or (args.phase in ("plan", "pack")) != (
        args.record or args.verify
    ):
        p.error("Need frozen inputs after planning. Record or verify plan and pack only.")
    if not 0 <= args.start < args.end <= 46 or (
        args.phase not in ("measure", "repeat") and (args.start, args.end) != (0, 46)
    ):
        p.error("Only use subranges of measurements")
    cfg, spec, plan, parts, known = prepare(args.plan)
    cases = plan["order"]
    keys = cases[args.start : args.end]
    if args.phase == "plan":
        rig.f.budget(PLAN.parent, args.output_reserve_gb, m.LIMIT)
        m.save(PLAN, plan, args.record)
        return
    if args.phase != "check":
        if args.root.is_symlink() or digest(args.library) != plan["library"]:
            raise ValueError("Unexpected library or state destination")
        for field in t.score.FIELDS:
            fields.parameters(args.parameters, field)
    if args.phase in ("measure", "repeat"):
        if args.phase == "measure":
            args.root.mkdir(parents=True, exist_ok=True)
        rig.f.budget(args.root, args.reserve_gb, len(keys) * 6_000_000)
        keys = keys if args.phase == "measure" else keys[::-1]
        jobs = [(args, cfg, key, parts[key[1]], known.get(tuple(key))) for key in keys]
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn")
        ) as workers:
            for i, done in enumerate(workers.map(run_one, jobs), 1):
                print(args.phase, i, len(keys), *done, flush=True)
        return
    if args.phase == "pack":
        rig.f.budget(RAW.parent, args.output_reserve_gb, 3 * m.LIMIT)
        trials, audit = collect(args, plan, parts, known)
        raw = c.encode(trials)
        if RAW.is_symlink() or len(raw) > m.LIMIT or RAW.exists() == args.record:
            raise ValueError("Unexpected cycle archive")
        if args.record:
            rig.save(RAW, gzip.compress(raw, mtime=0))
        if c.encode(m.reference.read(RAW)) != raw:
            raise ValueError("Stored cycles differ")
        m.save(AUDIT, audit, args.record)
    else:
        trials = m.reference.read(RAW)
        audit = read(AUDIT.parent, AUDIT.name)
    result = summary(args.plan, cfg, spec, plan, parts, known, trials, audit)
    m.save(RESULT, result, args.record)


if __name__ == "__main__":
    main()
