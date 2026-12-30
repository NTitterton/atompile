"""Freeze three service torques, then test the complete grid of loads and drawings."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import service_loads as a
from atompile.fetch import digest

if __package__:
    from . import path_trials as access
else:
    import path_trials as access

op = access.op
p, rig, encode = op.p, op.rig, op.encode
ROOT = Path("runs/service-loads")
SPEC = Path("configs/service-loads.json")
PIN = "4394a64357f11ced24fca9fde61114cf222aca16ea588951452802ab49dea522"
PLAN = Path("reports/service-loads-plan.json")
OUT = Path("reports/service-loads.json")
RAW = Path("reports/service-loads.json.gz")


def fixed():
    cfg = op.cycles.s.validate(SPEC, PIN)
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items())
        or tuple(cfg["calibration"]) != a.CALIBRATION
        or cfg["reference_pN_nm"] != a.NOMINAL
        or cfg["target_mdeg"] != float(a.TARGET)
        or cfg["increment_pN_nm"] != a.STEP
        or cfg["levels"] != len(a.LEVELS)
        or tuple(cfg["signs"]) != a.SIGNS
        or cfg["sectors"] != list(map(list, a.op.PAIRS.values()))
        or tuple(cfg["methods"]) != a.paths.METHODS
        or tuple(cfg["saving_percent"]) != a.paths.TARGETS
        or tuple(cfg["band_mdeg"]) != a.arc.BAND
        or cfg["recovery_A"] != a.arc.recovery.THRESHOLDS[1]
        or cfg["energy_eV"] != a.arc.recovery.ENERGY
    ):
        raise ValueError("Changed service brief")
    origins = cfg["sources"]
    old = op.locked(origins[str(op.PLAN)])
    new = access.design.locked(origins[str(access.s.PLAN)])
    a.paths.verify(new)
    return old, new


def plan(calibration):
    old, new = fixed()
    results = op.cycles.s.validate(op.OUT, calibration)
    raw = op.archive(op.RAW, None, False)
    if results != op.scores(old, digest(op.PLAN), raw):
        raise ValueError("Different calibration measurements")
    meta = dict(
        version="service-loads-plan-1",
        rules=PIN,
        script=digest(Path(__file__)),
        api=digest(Path(a.__file__)),
        calibrators=calibration,
        controls=digest(op.PLAN),
        nominees=digest(access.s.PLAN),
    )
    return dict(**meta, **a.predict(old, results, new)), old, new


def locked(pin):
    info = op.cycles.s.validate(PLAN, pin)
    now, old, new = plan(info["calibrators"])
    if info != now:
        raise ValueError("Changed service predictions")
    return info, old, new


def parts(old, new):
    known, roster = op.drawings()
    if roster != old["roster"]:
        raise ValueError("Changed control geometry")
    gears = access.recovery(new, digest(access.s.PLAN), old)
    gears.update({k: known[k] for k in a.CALIBRATION})
    if op.fixtures(gears) != old["fields"]:
        raise ValueError("Changed support or applied force")
    return gears


def states(row):
    n = row["magnitude"]
    output = {"zero.bin": row["zero"]}
    if type(n) is not int or set(row["loads"]) != {a.key(*x) for x in a.AXES}:
        raise ValueError("Unexpected signed test set")
    for pair, sign in a.AXES:
        item = row["loads"][a.key(pair, sign)]
        file = f"{pair}/{sign * n}"
        output[file + ".bin"] = item
        if item["release"] is not None:
            output[file + ".off.bin"] = item["release"]
    return output


def inspect(folder, row, size):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Missing trial folder")
    if {x.name for x in folder.iterdir() if x.is_dir()} != set(a.PAIRS):
        raise ValueError("Missing or extra loading axis")
    expected = {"record.json"}
    for name, step in states(row).items():
        if step["record"] is None:
            continue
        path = folder / name
        if (
            path.parent.is_symlink()
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != 48 * size
            or digest(path) != step["record"]["state_sha256"]
        ):
            raise ValueError("Changed coordinates or forces")
        expected.add(name)
    for pair in a.PAIRS:
        if (folder / pair).is_symlink():
            raise ValueError("Unexpected symlink")
    found = set()
    for item in folder.rglob("*"):
        name = item.relative_to(folder).as_posix()
        if item.is_symlink() or (not item.is_file() and name not in a.PAIRS):
            raise ValueError("Unexpected trial entry")
        if item.is_file():
            found.add(name)
    if found != expected or (folder / "record.json").read_bytes() != encode(row):
        raise ValueError("Changed service files")


@dataclass
class ServiceFixture(p.model.Fixture):
    """Allow only this planned magnitude in either direction and its release."""

    magnitude: int

    def external(self, nominal):
        m = self.magnitude
        if (
            type(m) is not int
            or m <= 0
            or m % a.STEP
            or type(nominal) is not int
            or nominal not in (0, m, -m)
        ):
            raise ValueError("Unscheduled service torque")
        return self.load * (nominal / a.rt.EV)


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
    proof = a.check(part.atoms.numbers, part.atoms.xyz, shares, ref[1], under, row)
    proof.update(p.inspect(engine, library, part, row, under))
    off, _ = op.cycles.solve(
        engine, library, part, frame, metric, shares, folder, tag + ".off", 0, ref, (row, under)
    )
    return dict(record=row, audit=proof, failure=None, release=off)


def trial(job):
    args, name, gear, n, settings, fields, limits = job
    root = args.root / args.level
    reverse = args.mode == "repeat"
    target = root / ("second" if reverse else "first") / name
    if target.is_symlink():
        raise ValueError("Invalid output path")
    engine = rig.Simulator.local()
    if not target.exists():
        with TemporaryDirectory(dir=target.parent, prefix="in-progress-") as tmp:
            folder = Path(tmp)
            first = p.model.Fixture.build(gear, 0)
            metric = p.scale.metric(first)
            zero, base = op.early.solve(
                engine, args.library, gear, first, metric, None, 0, folder, "zero", 0
            )
            loads = {}
            for pair in op.ranges(a.PAIRS, reverse):
                shares = a.op.layout(pair)
                frame = ServiceFixture(**vars(op.cycles.frame(gear, shares)), magnitude=n)
                if any(
                    not np.array_equal(getattr(frame, k), getattr(first, k))
                    for k in ("hub", "x", "z", "bonds", "order")
                ):
                    raise ValueError("Changed fixture")
                (folder / pair).mkdir()
                for sign in op.ranges(a.SIGNS, reverse):
                    key = a.key(pair, sign)
                    if base is None:
                        entry = dict(**op.early.stopped("No common zero"), release=None)
                    else:
                        entry = push(
                            engine,
                            args.library,
                            gear,
                            frame,
                            metric,
                            shares,
                            folder / pair,
                            n * sign,
                            (zero["record"], base),
                        )
                    loads[key] = entry
                    print(args.mode, args.level, name[:12], key, flush=True)
            row = dict(
                plan=args.plan, name=name, level=args.level, magnitude=n, zero=zero, loads=loads
            )
            a.evaluate(row, n, settings, fields, limits)
            rig.save(folder / "record.json", encode(row))
            inspect(folder, row, len(gear.atoms))
            folder.rename(target)
    row = read(target, args.plan, name, args.level, n, settings["follower_atoms"])
    a.evaluate(row, n, settings, fields, limits)
    if reverse:
        inspect(root / "first" / name, row, settings["follower_atoms"])
    return name


def read(folder, pin, name, level, n, count):
    path = folder / "record.json"
    if (
        folder.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > op.LIMIT
    ):
        raise ValueError("Missing or invalid service record")
    row = json.loads(path.read_bytes())
    if row["plan"] != pin or row["name"] != name or row["level"] != level or row["magnitude"] != n:
        raise ValueError("Mismatched service run")
    inspect(folder, row, count)
    return row


def sweep(args, info, old, new):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed simulator")
    gears = parts(old, new)
    known = info["profiles"]
    if set(gears) != set(known):
        raise ValueError("Different body list")
    reverse = args.mode == "repeat"
    root = args.root / args.level
    for folder in (args.root, root, root / ("second" if reverse else "first")):
        rig.accessible(folder, False, args.reserve_gb)
    if reverse and (
        (root / "first").is_symlink() or {x.name for x in (root / "first").iterdir()} != set(known)
    ):
        raise ValueError("Missing first pass")
    rig.f.budget(root, args.reserve_gb, 16000000 * len(known))
    rig.save(root / "plan.sha256", args.plan.encode())
    n = info["torques"][args.level]
    jobs = [
        (args, k, gears[k], n, known[k], old["fields"], old["limits"])
        for k in op.ranges(sorted(known), reverse)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(trial, jobs)) != set(known):
            raise ValueError("Incomplete torque panel")


def collect(root, info, pin):
    if root.is_symlink() or {x.name for x in root.iterdir()} != set(a.LEVELS):
        raise ValueError("Missing torque level")
    bodies = info["profiles"]
    all_levels = {}
    for level in a.LEVELS:
        n = info["torques"][level]
        top = root / level
        if top.is_symlink() or {p.name for p in top.iterdir()} != {
            "plan.sha256",
            "first",
            "second",
        }:
            raise ValueError("Wrong level contents")
        op.write_once(top / "plan.sha256", pin.encode(), True)
        rows = {}
        for part in (top / "first", top / "second"):
            if part.is_symlink() or {x.name for x in part.iterdir()} != set(bodies):
                raise ValueError("Wrong candidates")
            for key, settings in bodies.items():
                folder = part / key
                row = read(folder, pin, key, level, n, settings["follower_atoms"])
                if row != rows.setdefault(key, row):
                    raise ValueError("Different repeat")
        all_levels[level] = rows
    return all_levels


def result(plan, pin, old, rows):
    if any(s["plan"] != pin for level in rows.values() for s in level.values()):
        raise ValueError("Different service assignment")
    return dict(
        version="service-loads-1",
        rules=PIN,
        plan=pin,
        raw=digest(RAW),
        torques=plan["torques"],
        **a.score(plan, rows, old["fields"], old["limits"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "measure", "repeat", "pack", "check"))
    parser.add_argument("--calibration")
    parser.add_argument("--plan")
    parser.add_argument("--level", choices=a.LEVELS)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    planning = args.mode == "plan"
    if (
        (args.mode in ("plan", "pack")) != (args.verify or args.record)
        or planning != bool(args.calibration)
        or planning == bool(args.plan)
        or (args.mode in ("measure", "repeat")) != bool(args.level)
    ):
        parser.error(
            "Set --calibration for planning, --plan after. Use --level in each measurement pass. Use --record or --verify in plan and pack."
        )
    if args.record:
        rig.f.budget(PLAN.parent, args.output_reserve_gb, op.LIMIT * 2)
        if any(
            file.exists() or file.is_symlink() for file in ((PLAN,) if planning else (RAW, OUT))
        ):
            parser.error("Use fresh report paths")
    if planning:
        report, _, _ = plan(args.calibration)
        op.write_once(PLAN, encode(report), args.verify)
        print(digest(PLAN), report["torques"])
        return
    info, old, new = locked(args.plan)
    if args.level:
        sweep(args, info, old, new)
        return
    raw = collect(args.root, info, args.plan) if args.mode == "pack" else None
    rows = op.archive(RAW, raw, args.record)
    op.write_once(OUT, encode(result(info, args.plan, old, rows)), not args.record)
    print(digest(OUT))


if __name__ == "__main__":
    main()
