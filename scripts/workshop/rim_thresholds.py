"""Resolve signed deflections, returns and stop conditions near the fitted upper limits."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile import rim_thresholds as api
from atompile.fetch import digest

if __package__:
    from . import opposed_loads as op
    from . import rim_bounds as bounds
else:
    import opposed_loads as op
    import rim_bounds as bounds

cycles = op.cycles
rig, p, encode = op.rig, op.p, op.encode
CONFIG = Path("configs/rim-thresholds.json")
PIN = "d692306eac1d64c904e3b7c8567931e9a4c112b01e31683d12379c130c9a5c1a"
OUT = Path("reports/rim-thresholds.json")
RAW = Path("reports/rim-thresholds.json.gz")
ROOT = Path("runs/rim-thresholds")


def fixed():
    cfg = cycles.s.validate(CONFIG, PIN)
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["source"].items())
        or cfg["plan"] != bounds.PLAN
        or cfg["predicted"] != api.CENTERS
        or tuple(cfg["offsets"]) != api.OFFSETS
        or tuple(cfg["directions"]) != api.SIGNS
        or tuple(cfg["band_mdeg"]) != api.arc.BAND
        or cfg["energy_eV"] != api.arc.recovery.ENERGY
        or cfg["position_A"] != api.arc.recovery.THRESHOLDS[1]
    ):
        raise ValueError("Changed protocol")
    plan = cycles.s.check(cfg["plan"])
    fit = cycles.s.validate(bounds.REPORT, cfg["bounds"])
    if fit != bounds.compute():
        raise ValueError("Different optimum")
    _, limits = op.early.settings()
    return plan, fit, limits


def push(engine, library, part, frame, metric, shares, folder, n, ref):
    tag = str(n)
    path = folder / (tag + ".bin")
    try:
        _, row = p.original.reading(
            engine, library, frame, metric, ref[1][frame.order, :3], n, path
        )
    except ValueError as error:
        if str(error) not in op.early.sim.lab.FAILURES or path.is_symlink() or path.exists():
            raise
        return dict(**op.early.stopped(str(error)), release=None)
    under = p.positions(folder, path.name, row, len(frame.z))
    proof = api.check(part.atoms.numbers, part.atoms.xyz, shares, ref[1], under, row)
    proof.update(p.inspect(engine, library, part, row, under))
    off, _ = cycles.solve(
        engine, library, part, frame, metric, shares, folder, tag + ".off", 0, ref, (row, under)
    )
    return dict(record=row, audit=proof, failure=None, release=off)


def trial(job):
    args, part, name, shares, obs, pin = job
    reverse = args.mode == "repeat"
    phase = "second" if reverse else "first"
    folder = args.root / phase / name
    rig.accessible(folder, False, args.reserve_gb)
    engine = rig.Simulator.local()
    frame = cycles.frame(part, shares)
    metric = p.scale.metric(frame)
    zero, base = cycles.source(
        args.starts / phase / name, engine, args.library, part, pin, obs, shares
    )
    ref = zero["record"], base
    loads = {}
    for n in op.ranges(api.schedule(name), reverse):
        loads[str(n)] = push(engine, args.library, part, frame, metric, shares, folder, n, ref)
        print(args.mode, name, n, flush=True)
    record = dict(name=name, rules=PIN, shares=shares, zero=zero, loads=loads)
    rig.save(folder / "cycle.json", encode(record))
    cycles.validate(folder, record)
    if reverse:
        cycles.validate(args.root / "first" / name, record)
    return name


def measure(args, plan, fit):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed shared object")
    reverse = args.mode == "repeat"
    stage = "second" if reverse else "first"
    rig.accessible(args.root, False, args.reserve_gb)
    rig.accessible(args.root / stage, False, args.reserve_gb)
    if (
        args.starts.is_symlink()
        or (args.starts / stage).is_symlink()
        or (args.root / "first").is_symlink()
    ):
        raise ValueError("Missing original poses")
    op.write_once(args.root / "rules.sha256", PIN.encode(), reverse)
    old, parts = op.early.plan()
    if encode(old) != op.early.PLAN.read_bytes():
        raise ValueError("Different source drawings")
    prior = op.early.archive(None, False)
    choices = api.allocations(plan, fit)
    jobs = [
        (
            args,
            parts[k],
            k,
            choices[k]["shares"],
            prior[k]["zero"]["record"],
            plan["sources"][k]["zero"],
        )
        for k in op.ranges(tuple(api.CENTERS), reverse)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(trial, jobs)) != set(api.CENTERS):
            raise ValueError("Incomplete experiments")


def collect(root):
    if root.is_symlink() or {p.name for p in root.iterdir()} != {"rules.sha256", "first", "second"}:
        raise ValueError("Invalid trial set")
    op.write_once(root / "rules.sha256", PIN.encode(), True)
    items = {}
    for parent in (root / "first", root / "second"):
        if parent.is_symlink() or {p.name for p in parent.iterdir()} != set(api.CENTERS):
            raise ValueError("Unknown gear")
        for key in api.CENTERS:
            path = parent / key / "cycle.json"
            if (
                path.parent.is_symlink()
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size > op.LIMIT
            ):
                raise ValueError("Missing recording")
            doc = json.loads(path.read_bytes())
            if (
                doc["name"] != key
                or doc["rules"] != PIN
                or set(doc["loads"]) != {str(n) for n in api.schedule(key)}
            ):
                raise ValueError("Different trials")
            cycles.validate(path.parent, items.setdefault(key, doc))
    return items


def report(plan, fit, limits, entries):
    if any(row["rules"] != PIN for row in entries.values()):
        raise ValueError("Incorrect rules")
    return dict(
        version="rim-thresholds-1",
        rules=PIN,
        script=digest(Path(__file__)),
        grading=digest(Path(api.__file__)),
        raw=digest(RAW),
        **api.grades(plan, fit, entries, limits),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("measure", "repeat", "pack", "check"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--starts", type=Path, default=op.early.ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 4), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if (args.mode == "pack") != (args.record or args.verify):
        cli.error("Use --record or --verify when packing")
    plan, fit, limits = fixed()
    if args.mode in ("measure", "repeat"):
        measure(args, plan, fit)
        return
    if args.record:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
        if OUT.is_symlink() or OUT.exists():
            cli.error("Need a new report")
    raw = collect(args.root) if args.mode == "pack" else None
    entries = op.archive(RAW, raw, args.record)
    result = report(plan, fit, limits, entries)
    op.write_once(OUT, encode(result), not args.record)
    print(digest(OUT))


if __name__ == "__main__":
    main()
