"""Run Opposed Loads again, starting the two matched gears at a known negative release."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import conditioned_rim as a
from atompile import free_states
from atompile.fetch import digest

if __package__:
    from . import opposed_loads as original
else:
    import opposed_loads as original

op, cycles, rig, p = a.op, original.cycles, original.rig, original.p
SPEC = Path("configs/conditioned-rim.json")
PIN = "cfc74d93deb0dfae0065e7a0b149da6e52802769057f551f839ed8e555059d00"
ROOT = Path("runs/conditioned-rim")
OUT = Path("reports/conditioned-rim.json")
RAW = Path("reports/conditioned-rim.json.gz")


def inputs():
    spec = cycles.s.validate(SPEC, PIN)
    if (
        tuple(spec["bodies"]) != a.PAIR
        or spec["pulse"] != a.PULSE
        or spec["tie_mdeg"] != a.TOLERANCE
        or any(Path(f).is_symlink() or digest(Path(f)) != s for f, s in spec["inputs"].items())
    ):
        raise ValueError("Different controls")
    pin = spec["inputs"][str(original.PLAN)]
    plan = original.locked(pin)
    prior = original.archive(original.RAW, None, False)
    if original.encode(original.scores(plan, pin, prior)) != original.OUT.read_bytes():
        raise ValueError("Changed Opposed Loads score")
    zeros = a.prepare(prior, plan["limits"])
    if spec["starts"] != {k: r["state_sha256"] for k, r in zeros.items()}:
        raise ValueError("Missing release")
    return plan, prior, zeros


def reference(start, folder, engine, library, rotor, row):
    """Keep the converged coordinates exactly, including hydrogen site order."""
    source = a.PULSE + ".off.bin"
    if start.is_symlink() or not start.is_dir():
        raise ValueError("Invalid source")
    data = p.positions(start, source, row, len(rotor.atoms))
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    check = free_states.compare(z, x, 0, row, data, data[:, :3])
    check["axial_pN_nm"] = 0.0
    check.update(p.inspect(engine, library, rotor, row, data))
    rig.save(folder / "zero.bin", data.astype("<f8", copy=False).tobytes())
    if digest(folder / "zero.bin") != row["state_sha256"]:
        raise ValueError("Different preparation bytes")
    return dict(record=row, audit=check, failure=None), data


def measure(start, folder, library, rotor, source, reverse):
    engine = rig.Simulator.local()
    zero, data = reference(start, folder, engine, library, rotor, source)
    first = p.model.Fixture.build(rotor, 0)
    metric = p.scale.metric(first)
    ref = (source, data)
    loads = {}
    for key in original.ranges(list(op.GROUPS), reverse):
        shares = op.layout(key)
        frame = cycles.frame(rotor, shares)
        if any(
            not np.array_equal(getattr(frame, k), getattr(first, k))
            for k in ("x", "z", "hub", "bonds", "order")
        ):
            raise ValueError("Changed fixture")
        prefix = (engine, library, rotor, frame, metric, shares, folder)
        for load in original.ranges(op.shared.SIGNS, reverse):
            tag = f"{key}.{load}"
            push, y = cycles.solve(*prefix, tag, load, ref)
            release = None
            if y is not None:
                release, _ = cycles.solve(*prefix, tag + ".off", 0, ref, (push["record"], y))
            loads[tag] = dict(**push, release=release)
            print("repeat" if reverse else "measure", len(rotor.atoms), tag, flush=True)
    return dict(zero=zero, loads=loads)


def trial(job):
    args, name, rotor, source, limits = job
    reverse = args.mode == "repeat"
    order = "second" if reverse else "first"
    start = args.starts / order / name
    target = args.root / order / name
    if target.is_symlink() or (args.starts / order).is_symlink():
        raise ValueError("Invalid run")
    if not target.exists():
        with TemporaryDirectory(prefix="in-progress-", dir=target.parent) as tmp:
            folder = Path(tmp)
            row = dict(
                name=name,
                plan=PIN,
                source=a.PULSE,
                **measure(start, folder, args.library, rotor, source, reverse),
            )
            rig.save(folder / "record.json", original.encode(row))
            original.inspect(folder, row, len(rotor.atoms))
            folder.rename(target)
    file = target / "record.json"
    if file.is_symlink() or not file.is_file() or file.stat().st_size > original.LIMIT:
        raise ValueError("Missing or unsafe record")
    saved = json.loads(file.read_bytes())
    original.inspect(target, saved, len(rotor.atoms))
    if (
        saved["plan"] != PIN
        or saved["name"] != name
        or saved["source"] != a.PULSE
        or saved["zero"]["record"] != source
        or op.arc.point(saved["zero"], 0, limits) != "resolved"
    ):
        raise ValueError("Changed reference")
    if reverse:
        original.inspect(args.root / "first" / name, saved, len(rotor.atoms))
    return name


def run(args, plan, zeros):
    if args.starts.is_symlink() or digest(args.library) != p.original.LIBRARY:
        raise ValueError("Wrong engine or folder")
    gears, stock = original.drawings()
    if stock != plan["roster"] or original.fixtures(gears) != plan["fields"]:
        raise ValueError("Changed fixture")
    reverse = args.mode == "repeat"
    for path in (args.root, args.root / ("second" if reverse else "first")):
        rig.accessible(path, False, args.reserve_gb)
    rig.f.budget(args.root, args.reserve_gb, 32000000)
    rig.save(args.root / "plan.sha256", PIN.encode())
    if reverse and (
        (args.root / "first").is_symlink()
        or {p.name for p in (args.root / "first").iterdir()} != set(a.PAIR)
    ):
        raise ValueError("Missing first pass")
    jobs = [(args, k, gears[k], zeros[k], plan["limits"]) for k in original.ranges(a.PAIR, reverse)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(trial, jobs)) != set(a.PAIR):
            raise ValueError("Incomplete comparison")


def report(plan, prior, entries):
    if any(item["plan"] != PIN for item in entries.values()):
        raise ValueError("Unrecognized rules")
    return dict(
        version="conditioned-rim-1",
        rules=PIN,
        source=digest(original.OUT),
        script=digest(Path(__file__)),
        raw=digest(RAW),
        **a.score(plan, prior, entries),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("measure", "repeat", "pack", "check"))
    cli.add_argument("--starts", type=Path, default=original.ROOT)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    grp = cli.add_mutually_exclusive_group()
    grp.add_argument("--record", action="store_true")
    grp.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if (args.mode == "pack") != (args.record or args.verify):
        cli.error("Use --record or --verify for pack only.")
    plan, prior, zeros = inputs()
    if args.mode in ("measure", "repeat"):
        return run(args, plan, zeros)
    if args.record:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * original.LIMIT)
        if OUT.is_symlink() or OUT.exists():
            cli.error("Use a fresh output path.")
    roster = {k: plan["roster"][k] for k in a.PAIR}
    raw = original.collect(args.root, PIN, roster) if args.mode == "pack" else None
    rows = original.archive(RAW, raw, args.record)
    original.write_once(OUT, original.encode(report(plan, prior, rows)), not args.record)
    print(digest(OUT))


if __name__ == "__main__":
    main()
