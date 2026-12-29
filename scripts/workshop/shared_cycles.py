"""Check simultaneous positive and negative torque allocations on isolated free rims."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import shared_states as grade
from atompile.fetch import digest
from nanollm.workshop import shared_load as s

if __package__:
    from . import rim_arcs as earlier
else:
    import rim_arcs as earlier

p, rig, encode = earlier.p, earlier.rig, earlier.encode
ROOT = Path("runs/shared-load")


def frame(rotor, shares):
    original = p.model.Fixture.build(rotor, 0)
    hub, force = grade.applied(rotor.atoms.numbers, rotor.atoms.xyz, shares)
    if not np.array_equal(hub[original.order], original.hub):
        raise ValueError("Moved hub")
    return replace(original, load=force[original.order])


def solve(engine, library, rotor, hold, metric, shares, folder, tag, load, zero, loaded=None):
    start = zero if loaded is None else loaded
    _, values = start
    path = folder / (tag + ".bin")
    try:
        _, row = p.original.reading(
            engine, library, hold, metric, values[hold.order, :3], load, path
        )
    except ValueError as ex:
        if str(ex) not in earlier.sim.lab.FAILURES or path.is_symlink() or path.exists():
            raise
        return earlier.stopped(str(ex)), None
    state = p.positions(folder, path.name, row, len(hold.z))
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    proof = grade.check(z, x, shares, values[:, :3], state, row)
    if loaded is not None:
        proof = grade.off(z, zero[1], loaded[1], state, zero[0], loaded[0], row, proof, shares, x)
    proof.update(p.inspect(engine, library, rotor, row, state))
    return dict(failure=None, record=row, audit=proof), state


def source(start, engine, library, rotor, expected, observation, shares):
    if start.is_symlink() or not start.is_dir() or observation["state_sha256"] != expected:
        raise ValueError("Distinct starting pose")
    state = p.positions(start, "zero.bin", observation, len(rotor.atoms))
    proof = grade.check(
        rotor.atoms.numbers, rotor.atoms.xyz, shares, state[:, :3], state, observation
    )
    proof.update(p.inspect(engine, library, rotor, observation, state))
    return dict(failure=None, record=observation, audit=proof), state


def validate(folder, record):
    if folder.is_symlink() or not folder.is_dir() or (folder / "cycle.json").is_symlink():
        raise ValueError("Invalid load folder")
    expected = {"cycle.json"}
    for tag, entry in record["loads"].items():
        for tail, point in (("", entry), (".off", entry["release"])):
            if point is None or point["record"] is None:
                continue
            path = folder / (tag + tail + ".bin")
            if (
                path.is_symlink()
                or not path.is_file()
                or digest(path) != point["record"]["state_sha256"]
            ):
                raise ValueError("Changed atomic state")
            expected.add(path.name)
    if {k.name for k in folder.iterdir()} != expected or (
        folder / "cycle.json"
    ).read_bytes() != encode(record):
        raise ValueError("Wrong state inventory")


def run_one(job):
    args, task, rotor, predicted, zero_hash, obs = job
    verify = args.mode == "repeat"
    source_dir = "second" if verify else "first"
    name = ".".join(task)
    folder = args.root / source_dir / name
    rig.accessible(folder, False, args.reserve_gb)
    shares = predicted["shares"]
    engine = rig.Simulator.local()
    hold = frame(rotor, shares)
    metric = p.scale.metric(hold)
    zero, base = source(
        args.starts / source_dir / task[0], engine, args.library, rotor, zero_hash, obs, shares
    )
    ref = (zero["record"], base)
    data = {}
    for sign in reversed(grade.SIGNS) if verify else grade.SIGNS:
        key = str(sign)
        prefix = (engine, args.library, rotor, hold, metric, shares, folder)
        point, values = solve(*prefix, key, sign, ref)
        off = None
        if values is not None:
            off, _ = solve(*prefix, key + ".off", 0, ref, (point["record"], values))
        data[key] = dict(**point, release=off)
    record = dict(name=name, plan=args.plan, shares=shares, zero=zero, loads=data)
    rig.save(folder / "cycle.json", encode(record))
    validate(folder, record)
    if verify:
        validate(args.root / "first" / name, record)
    return name


def sweep(args, plan, rotors):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed LAMMPS build")
    earlier.rig.accessible(args.root, False, args.reserve_gb)
    phase = "second" if args.mode == "repeat" else "first"
    rig.accessible(args.root / phase, False, args.reserve_gb)
    if args.starts.is_symlink() or (args.starts / phase).is_symlink():
        raise ValueError("Need original starts")
    rig.f.budget(args.root, args.reserve_gb, 3_000_000 * (args.end - args.start))
    s.write_once(args.root / "plan.sha256", args.plan.encode(), phase == "second")
    prior = earlier.archive(None, False)
    todo = []
    for name, key in grade.KEYS[args.start : args.end]:
        choice = plan["drawings"][name]["layouts"][key]
        todo.append(
            (
                args,
                (name, key),
                rotors[name],
                choice,
                plan["sources"][name]["zero"],
                prior[name]["zero"]["record"],
            )
        )
    if phase == "second":
        todo.reverse()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, done in enumerate(pool.map(run_one, todo), 1):
            print(args.mode, i, len(todo), done, flush=True)


def inventory(args):
    if args.root.is_symlink() or {p.name for p in args.root.iterdir()} != {
        "first",
        "second",
        "plan.sha256",
    }:
        raise ValueError("Unexpected measurement inventory")
    s.write_once(args.root / "plan.sha256", args.plan.encode(), True)
    keys = [".".join(key) for key in grade.KEYS]
    entries = {}
    for folder in (args.root / "first", args.root / "second"):
        if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(keys):
            raise ValueError("Missing assignment")
        for name in keys:
            sub = folder / name
            file = sub / "cycle.json"
            if sub.is_symlink() or file.is_symlink() or file.stat().st_size > s.LIMIT:
                raise ValueError("Invalid result")
            record = json.loads(file.read_bytes())
            if record["name"] != name or record["plan"] != args.plan:
                raise ValueError("Wrong simulation")
            validate(sub, entries.setdefault(name, record))
    return entries


def summary(plan, sha, records, limits):
    for name, metric in records.items():
        if metric["name"] != name or metric["plan"] != sha:
            raise ValueError("Changed assignment")
    # Distinct requested optimizations may choose the exact same load field.
    duplicate = {}
    for name, entry in records.items():
        key = (name.split(".")[0], tuple(entry["shares"]))
        if duplicate.setdefault(key, entry["loads"]) != entry["loads"]:
            raise ValueError("Inconsistent repeated allocation")
    return dict(
        version="shared-load-1",
        rules=s.PIN,
        plan=sha,
        raw=digest(s.RAW),
        script=digest(Path(__file__)),
        grading=digest(Path(grade.__file__)),
        unique=len(duplicate),
        **grade.results(plan, records, limits),
    )


def archive(entries, record):
    if s.RAW.is_symlink() or record and s.RAW.exists():
        raise ValueError("Need a new destination")
    if record:
        data = encode(entries)
        if len(data) > s.LIMIT:
            raise ValueError("Large result")
        s.write_once(s.RAW, gzip.compress(data, mtime=0), False)
    if s.RAW.stat().st_size > s.LIMIT:
        raise ValueError("Unexpected archive")
    with gzip.open(s.RAW, "rb") as stream:
        data = stream.read(s.LIMIT + 1)
    if (
        len(data) > s.LIMIT
        or encode(result := json.loads(data)) != data
        or entries is not None
        and entries != result
    ):
        raise ValueError("Changed records")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("measure", "repeat", "pack", "check"))
    p.add_argument("--plan", required=True)
    p.add_argument("--starts", type=Path, default=earlier.ROOT)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=len(grade.KEYS))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if (args.mode == "pack") != (args.verify or args.record):
        p.error("Use --record or --verify for pack")
    if not 0 <= args.start < args.end <= len(grade.KEYS):
        p.error("Invalid range")
    plan = s.check(args.plan)
    _, limits = earlier.settings()
    if args.mode in ("measure", "repeat"):
        stock, rotors = earlier.plan()
        if encode(stock) != earlier.PLAN.read_bytes():
            raise ValueError("Changed assembly set")
        sweep(args, plan, rotors)
        return
    if args.start or args.end != len(grade.KEYS):
        p.error("Check all cases")
    if args.record and (s.OUT.is_symlink() or s.OUT.exists()):
        p.error("Use a new output")
    if args.record:
        rig.f.budget(s.OUT.parent, args.output_reserve_gb, s.LIMIT * 2)
    records = archive(inventory(args) if args.mode == "pack" else None, args.record)
    result = summary(plan, args.plan, records, limits)
    s.write_once(s.OUT, encode(result), not args.record)
    print(digest(s.OUT))


if __name__ == "__main__":
    main()
