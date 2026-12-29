"""Measure the compliance of four existing bodies under diametrically opposed loads."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import opposed_loads as api
from atompile.fetch import digest
from nanollm.workshop import five_loads, sectors
from nanollm.workshop.tooth_scan import write_once

if __package__:
    from . import shared_cycles as cycles
else:
    import shared_cycles as cycles

early, p, rig, encode = cycles.earlier, cycles.p, cycles.rig, cycles.encode
SPEC = Path("configs/opposed-loads.json")
PIN = "d973c3206346c3c6b30fb29333732feb7958ae4a3f77922d8b2c069136f8254b"
ROOT = Path("runs/opposed-loads")
PLAN = Path("reports/opposed-loads-plan.json")
OUT = Path("reports/opposed-loads.json")
RAW = Path("reports/opposed-loads.json.gz")
LIMIT = 8_000_000


def protocol():
    cfg = cycles.s.validate(SPEC, PIN)
    _, limits = early.settings()
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["inputs"].items())
        or tuple(cfg["bodies"]) != api.BODIES
        or cfg["positions"] != 8
        or cfg["main"] != list(map(list, api.PAIRS.values()))
        or cfg["diagnostic"] != list(api.design.ANGLES)
        or cfg["equal_shares"] is not True
        or tuple(cfg["load_pN_nm"]) != api.shared.SIGNS
        or tuple(cfg["deflection_mdeg"]) != api.arc.BAND
        or cfg["site_A"] != api.arc.recovery.THRESHOLDS[1]
        or cfg["energy_eV"] != api.arc.recovery.ENERGY
    ):
        raise ValueError("Changed load schedule")
    return limits


def spring(part):
    sites, first, second = sectors.spring.edges(part.atoms.numbers, part.bonds)
    x = part.atoms.xyz[sites]
    _, forces = sectors.loads(x, False)
    w = np.array([api.design.weights(api.layout(key)) for key in api.GROUPS])
    target = np.einsum("ijk,lk->ijl", forces, w)
    stiffness, checks = sectors.equilibrium(x, first, second, target)
    return dict(stiffness_A2=dict(zip(api.GROUPS, stiffness.tolist(), strict=True)), checks=checks)


def drawings():
    prior = json.loads(five_loads.DRAWINGS.read_bytes())["drawings"]
    machines = five_loads.fleet()
    gears, roster = {}, {}
    for key in api.BODIES:
        q = five_loads.describe(machines[key])
        if q != {k: prior[key][k] for k in q} or not prior[key]["within_envelope"]:
            raise ValueError("Changed machine or installation")
        gears[key] = machines[key].machine.follower
        roster[key] = q
    return gears, roster


def fixtures(gears):
    supports = json.loads(early.PLAN.read_bytes())["contacts"]
    common = None
    for rotor in gears.values():
        contacts = [p.panel.common(p.model.Fixture.build(rotor, j)) for j in api.design.ANGLES]
        fields = {k: api.field(rotor.atoms.numbers, rotor.atoms.xyz, k) for k in api.GROUPS}
        if common is None:
            common = fields
        if contacts != supports or encode(common) != encode(fields):
            raise ValueError("Changed support or torque")
    return common


def plan():
    limits = protocol()
    gears, roster = drawings()
    return dict(
        version="opposed-loads-plan-1",
        rules=PIN,
        runner=digest(Path(__file__)),
        grading=digest(Path(api.__file__)),
        source=p.evidence(),
        limits=limits,
        fields=fixtures(gears),
        roster=roster,
        spring={key: spring(body) for key, body in gears.items()},
    )


def locked(pin):
    limits = protocol()
    q = cycles.s.validate(PLAN, pin)
    if (
        q["rules"] != PIN
        or q["runner"] != digest(Path(__file__))
        or q["grading"] != digest(Path(api.__file__))
        or q["source"] != p.evidence()
        or q["limits"] != limits
        or set(q["roster"]) != set(api.BODIES)
    ):
        raise ValueError("Unexpected plan")
    return q


def ranges(values, back):
    return reversed(values) if back else values


def measure(engine, library, rotor, folder, reverse):
    first = p.model.Fixture.build(rotor, 0)
    metric = p.scale.metric(first)
    zero, base = early.solve(engine, library, rotor, first, metric, None, 0, folder, "zero", 0)
    loads = {}
    for key in ranges(list(api.GROUPS), reverse):
        shares = api.layout(key)
        frame = cycles.frame(rotor, shares)
        if any(
            not np.array_equal(getattr(frame, k), getattr(first, k))
            for k in ("x", "z", "hub", "bonds", "order")
        ):
            raise ValueError("Changed fixture")
        for load in ranges(api.shared.SIGNS, reverse):
            tag = f"{key}.{load}"
            if base is None:
                loads[tag] = dict(**early.stopped("No common zero"), release=None)
                continue
            ref = zero["record"], base
            prefix = (engine, library, rotor, frame, metric, shares, folder)
            point, y = cycles.solve(*prefix, tag, load, ref)
            off = None
            if y is not None:
                off, _ = cycles.solve(*prefix, tag + ".off", 0, ref, (point["record"], y))
            loads[tag] = dict(**point, release=off)
            print(folder.name, tag, "complete", flush=True)
    return dict(zero=zero, loads=loads)


def inspect(folder, record, count):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Invalid state folder")
    targets = {"zero": record["zero"]}
    if set(record["loads"]) != {f"{k}.{v}" for k, v in api.CASES}:
        raise ValueError("Missing load")
    for tag, entry in record["loads"].items():
        targets[tag] = entry
        if entry["release"] is not None:
            targets[tag + ".off"] = entry["release"]
    expected = {"record.json"}
    for name, r in targets.items():
        if not r["record"]:
            continue
        path = folder / (name + ".bin")
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != 48 * count
            or digest(path) != r["record"]["state_sha256"]
        ):
            raise ValueError("Different coordinates or forces")
        expected.add(path.name)
    file = folder / "record.json"
    if (
        file.is_symlink()
        or not file.is_file()
        or file.stat().st_size > LIMIT
        or file.read_bytes() != encode(record)
        or {path.name for path in folder.iterdir()} != expected
    ):
        raise ValueError("Changed state inventory")


def trial(item):
    args, key, rotor = item
    reverse = args.mode == "repeat"
    folder = args.root / ("second" if reverse else "first") / key
    rig.accessible(folder, False, args.reserve_gb)
    record = dict(
        name=key,
        plan=args.plan,
        **measure(rig.Simulator.local(), args.library, rotor, folder, reverse),
    )
    rig.save(folder / "record.json", encode(record))
    inspect(folder, record, len(rotor.atoms))
    if reverse:
        inspect(args.root / "first" / key, record, len(rotor.atoms))
    return key


def sweep(args, gears):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed engine")
    reverse = args.mode == "repeat"
    rig.accessible(args.root, False, args.reserve_gb)
    rig.accessible(args.root / ("second" if reverse else "first"), False, args.reserve_gb)
    rig.f.budget(args.root, args.reserve_gb, 16000000 * len(gears))
    write_once(args.root / "plan.sha256", args.plan.encode(), reverse)
    if reverse and ((args.root / "first").is_symlink() or not (args.root / "first").is_dir()):
        raise ValueError("Missing first pass")
    todo = [(args, k, gears[k]) for k in ranges(list(gears), reverse)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for name in pool.map(trial, todo):
            print(args.mode, name, flush=True)


def collect(root, sha, roster):
    if root.is_symlink() or {k.name for k in root.iterdir()} != {"first", "second", "plan.sha256"}:
        raise ValueError("Need exactly two passes")
    write_once(root / "plan.sha256", sha.encode(), True)
    records = {}
    for parent in (root / "first", root / "second"):
        if parent.is_symlink() or {k.name for k in parent.iterdir()} != set(roster):
            raise ValueError("Changed drawing inventory")
        for key, spec in roster.items():
            folder = parent / key
            path = folder / "record.json"
            if (
                folder.is_symlink()
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size > LIMIT
            ):
                raise ValueError("Invalid measurement file")
            row = json.loads(path.read_bytes())
            if row["plan"] != sha or row["name"] != key:
                raise ValueError("Changed measurement")
            inspect(folder, records.setdefault(key, row), spec["follower_atoms"])
    return records


def archive(path, records, record):
    if path.is_symlink() or record and path.exists():
        raise ValueError("Need a fresh result")
    if record:
        data = encode(records)
        if len(data) > LIMIT:
            raise ValueError("Excessive output")
        write_once(path, gzip.compress(data, mtime=0), False)
    if not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Invalid results")
    with gzip.open(path, "rb") as stream:
        data = stream.read(LIMIT + 1)
    if (
        len(data) > LIMIT
        or encode(results := json.loads(data)) != data
        or records is not None
        and results != records
    ):
        raise ValueError("Different measurements")
    return results


def scores(q, sha, entries):
    for key, row in entries.items():
        if row["name"] != key or row["plan"] != sha:
            raise ValueError("Wrong experiment")
    return dict(
        version="opposed-loads-1",
        rules=PIN,
        plan=sha,
        raw=digest(RAW),
        **api.score(q["roster"], entries, q["fields"], q["limits"]),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("plan", "measure", "repeat", "pack", "check"))
    cli.add_argument("--plan")
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    grp = cli.add_mutually_exclusive_group()
    grp.add_argument("--record", action="store_true")
    grp.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if (args.mode in ("plan", "pack")) != (args.record or args.verify) or (args.mode == "plan") != (
        args.plan is None
    ):
        cli.error("Use --record or --verify for plan and pack. Supply --plan after planning.")
    if args.record:
        rig.f.budget(PLAN.parent, args.output_reserve_gb, 2 * LIMIT)
        path = PLAN if args.mode == "plan" else OUT
        if path.is_symlink() or path.exists():
            cli.error("Use a fresh report path")
    if args.mode == "plan":
        write_once(PLAN, encode(plan()), args.verify)
        print(digest(PLAN))
        return
    q = locked(args.plan)
    if args.mode in ("measure", "repeat"):
        gears, roster = drawings()
        if q["roster"] != roster or q["fields"] != fixtures(gears):
            raise ValueError("Changed drawings or loads")
        sweep(args, gears)
        return
    raw = collect(args.root, args.plan, q["roster"]) if args.mode == "pack" else None
    entries = archive(RAW, raw, args.record)
    result = scores(q, args.plan, entries)
    write_once(OUT, encode(result), not args.record)
    print(digest(OUT))


if __name__ == "__main__":
    main()
