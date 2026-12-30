"""Test all three loads using the same previously released atomic coordinates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import free_states
from atompile import prepared_gears as g
from atompile.fetch import digest

if __package__:
    from . import service_loads as s
else:
    import service_loads as s

op, rig, p, encode = s.op, s.rig, s.p, s.encode
SPEC = Path("configs/prepared-gears.json")
PIN = "b2eb37caf7625b7d38c735da2b12f909c00c63dd26032de9d95515701db998c3"
ROOT = Path("runs/prepared-gears")
OUT = Path("reports/prepared-gears.json")
RAW = Path("reports/prepared-gears.json.gz")


def inputs():
    cfg = op.cycles.s.validate(SPEC, PIN)
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["inputs"].items())
        or cfg["service_pN_nm"] != list(g.TORQUES.values())
        or cfg["preparation"]
        != dict(level=g.PREPARATION, pair="04", sign=-1, torque_pN_nm=-1265, cycles=1)
    ):
        raise ValueError("Changed preparation request or sources")
    pin = cfg["inputs"][str(s.PLAN)]
    info, old, new = s.locked(pin)
    raw = op.archive(s.RAW, None, False)
    baseline = s.result(info, pin, old, raw)
    if s.OUT.read_bytes() != encode(baseline):
        raise ValueError("Changed original grades")
    starts = g.origins(cfg, baseline, raw, old["limits"])
    chosen = dict(info, profiles={name: info["profiles"][name] for name in starts})
    return cfg, chosen, old, new, baseline, starts


def initial(start, gear, source, engine, library):
    if start.is_symlink() or not start.is_dir():
        raise ValueError("Missing released structure")
    data = p.positions(start, "-1265.off.bin", source, len(gear.atoms))
    audit = free_states.compare(gear.atoms.numbers, gear.atoms.xyz, 0, source, data, data[:, :3])
    audit["axial_pN_nm"] = 0.0
    audit.update(p.inspect(engine, library, gear, source, data))
    return dict(record=source, audit=audit, failure=None), data


def simulate(args, folder, gear, ref, data, reverse):
    engine = rig.Simulator.local()
    library = args.library
    first = p.model.Fixture.build(gear, 0)
    metric = p.scale.metric(first)
    n = g.TORQUES[args.level]
    rig.save(folder / "zero.bin", data.astype("<f8", copy=False).tobytes())
    if digest(folder / "zero.bin") != ref["record"]["state_sha256"]:
        raise ValueError("Altered starting bytes")
    loads = {}
    for pair in op.ranges(s.a.PAIRS, reverse):
        shares = s.a.op.layout(pair)
        frame = s.ServiceFixture(**vars(op.cycles.frame(gear, shares)), magnitude=n)
        if any(
            not np.array_equal(getattr(frame, k), getattr(first, k))
            for k in ("hub", "x", "z", "bonds", "order")
        ):
            raise ValueError("Changed support")
        (folder / pair).mkdir()
        for sign in op.ranges(s.a.SIGNS, reverse):
            key = s.a.key(pair, sign)
            loads[key] = s.push(
                engine,
                library,
                gear,
                frame,
                metric,
                shares,
                folder / pair,
                n * sign,
                (ref["record"], data),
            )
            print(args.mode, args.level, ref["record"]["state_sha256"][:8], key, flush=True)
    return loads


def trial(job):
    args, name, gear, src, profile, fields, limits = job
    reverse = args.mode == "repeat"
    side = "second" if reverse else "first"
    old = args.starts / g.PREPARATION
    saved = old / side / name
    dest = args.root / args.level / side / name
    if any(q.is_symlink() for q in (args.starts, old, old / side, saved, dest)):
        raise ValueError("Unexpected redirected input")
    zero, data = initial(saved / "04", gear, src, rig.Simulator.local(), args.library)
    n = g.TORQUES[args.level]
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent, prefix="work-") as tmp:
            folder = Path(tmp)
            loads = simulate(args, folder, gear, zero, data, reverse)
            row = dict(plan=PIN, name=name, level=args.level, magnitude=n, zero=zero, loads=loads)
            s.a.evaluate(row, n, profile, fields, limits)
            rig.save(folder / "record.json", encode(row))
            s.inspect(folder, row, len(gear.atoms))
            folder.rename(dest)
    row = s.read(dest, PIN, name, args.level, n, profile["follower_atoms"])
    if encode(row["zero"]) != encode(zero):
        raise ValueError("Changed preparation")
    s.a.evaluate(row, n, profile, fields, limits)
    if reverse:
        s.inspect(args.root / args.level / "first" / name, row, len(gear.atoms))
    return name


def sweep(args, info, old, new, starts):
    if digest(args.library) != p.original.LIBRARY or args.root.resolve() == args.starts.resolve():
        raise ValueError("Changed engine or work directory")
    gears = s.parts(old, new)
    reverse = args.mode == "repeat"
    folder = args.root / args.level
    names = sorted(starts)
    for loc in (args.root, folder, folder / ("second" if reverse else "first")):
        rig.accessible(loc, False, args.reserve_gb)
    if reverse and (
        (folder / "first").is_symlink()
        or {q.name for q in (folder / "first").iterdir()} != set(names)
    ):
        raise ValueError("Missing first trial")
    rig.f.budget(folder, args.reserve_gb, 16_000_000 * len(names))
    rig.save(folder / "plan.sha256", PIN.encode())
    jobs = [
        (args, k, gears[k], starts[k], info["profiles"][k], old["fields"], old["limits"])
        for k in op.ranges(names, reverse)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(trial, jobs)) != set(names):
            raise ValueError("Missing service results")


def report(cfg, info, old, before, starts, rows):
    return dict(
        version="prepared-service-1",
        protocol=PIN,
        prior=digest(s.OUT),
        raw=digest(RAW),
        runner=digest(Path(__file__)),
        scorer=digest(Path(g.__file__)),
        **g.score(cfg, PIN, before, starts, info, old["fields"], old["limits"], rows),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("origins", "measure", "repeat", "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--starts", type=Path, default=s.ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--level", choices=s.a.LEVELS)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if bool(args.level) != (args.mode in ("measure", "repeat")):
        cli.error("Specify a level when measuring or repeating")
    cfg, info, old, new, baseline, starts = inputs()
    if args.level:
        sweep(args, info, old, new, starts)
    elif args.mode == "origins":
        if digest(args.library) != p.original.LIBRARY:
            raise ValueError("Unexpected simulator")
        gears = s.parts(old, new)
        for name, src in starts.items():
            for side in ("first", "second"):
                start = args.starts / g.PREPARATION / side / name / "04"
                zero, _ = initial(start, gears[name], src, rig.Simulator.local(), args.library)
                if s.a.arc.point(zero, 0, old["limits"]) != "resolved":
                    raise ValueError("Unresolved new reference")
            print(name[:12], src["state_sha256"], flush=True)
    else:
        recording = args.mode == "record"
        if recording:
            if any(q.is_symlink() or q.exists() for q in (RAW, OUT)):
                raise ValueError("Use fresh output paths")
            rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
        raw = s.collect(args.root, info, PIN) if args.mode != "check" else None
        rows = op.archive(RAW, raw, recording)
        result = report(cfg, info, old, baseline, starts, rows)
        op.write_once(OUT, encode(result), not recording)
        print(digest(OUT), result["tests"])


if __name__ == "__main__":
    main()
