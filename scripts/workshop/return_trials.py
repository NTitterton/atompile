"""Screen all trades on the missed return, then test the complete frozen shortlist."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import return_scores as g
from atompile.fetch import digest
from nanollm.workshop import return_players as players

if __package__:
    from . import service_loads as s
else:
    import service_loads as s

inventory, task = players.inventory, g.task
op, p, rig, encode = s.op, s.p, s.rig, s.encode
PLAN = "f3770c122ee46577eea482a6333af4b3786252d86aa3d284d29e7c8376bd5037"
SERVICE = "c4f4255efa288cc5b50ee2bcbddee6efbb1e76089bdcc46c850ce3ead7c0ffa9"
FIRST = Path("reports/return-exchange-screen.json")
SCREEN = Path("reports/return-exchange-screen.json.gz")
OUT = Path("reports/return-exchange.json")
RAW = Path("reports/return-exchange.json.gz")
PASSES = ("first", "second")


def inputs(picks):
    drawing, report = players.locked(PLAN, picks)
    source, old, _ = s.locked(SERVICE)
    if source["torques"] != task.LEVELS or drawing["counts"] != [7310, 3584, 12828]:
        raise ValueError("Different load or material")
    profiles = {
        item["carbon_sha256"]: g.profile(item, source["calibration"])
        for item in drawing["children"]
    }
    return drawing, report, profiles, old


def geometry(drawing, i, fields):
    key, part = inventory.rotor(drawing["row"], i, drawing["deleted"])
    if (
        key != g.name(drawing, i)
        or list(inventory.cp.p.composition(part)) != drawing["counts"]
        or op.fixtures({key: part}) != fields
    ):
        raise ValueError("Different drawing, support or composition")
    return part


def simulate(folder, gear, library):
    engine = rig.Simulator.local()
    first = p.model.Fixture.build(gear, 0)
    metric = p.scale.metric(first)
    zero, base = op.early.solve(engine, library, gear, first, metric, None, 0, folder, "zero", 0)
    shares = s.a.op.layout(g.PAIR)
    frame = s.ServiceFixture(**vars(op.cycles.frame(gear, shares)), magnitude=g.N)
    if any(
        not np.array_equal(getattr(frame, k), getattr(first, k))
        for k in ("hub", "x", "z", "bonds", "order")
    ):
        raise ValueError("Different service fixture")
    sub = folder / g.PAIR
    sub.mkdir()
    if base is None:
        entry = dict(**op.early.stopped("No common zero"), release=None)
    else:
        entry = s.push(
            engine, library, gear, frame, metric, shares, sub, g.SIGN * g.N, (zero["record"], base)
        )
    return dict(zero=zero, loads={g.TAG: entry})


def inspect(folder, key, pin):
    path = folder / "record.json"
    if (
        folder.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > op.LIMIT
        or (folder / g.PAIR).is_symlink()
        or not (folder / g.PAIR).is_dir()
    ):
        raise ValueError("Missing single-cycle record")
    doc = json.loads(path.read_bytes())
    if (
        doc["plan"] != pin
        or doc["name"] != key
        or doc["level"] != g.LEVEL
        or doc["magnitude"] != g.N
        or set(doc["loads"]) != {g.TAG}
        or path.read_bytes() != encode(doc)
    ):
        raise ValueError("Mismatched single-cycle record")
    step = doc["loads"][g.TAG]
    tag = f"{g.PAIR}/{g.SIGN * g.N}"
    wanted = {"record.json", g.PAIR}
    for label, item in (
        ("zero.bin", doc["zero"]),
        (tag + ".bin", step),
        (tag + ".off.bin", step["release"]),
    ):
        if item is None or item["record"] is None:
            continue
        target = folder / label
        if (
            target.is_symlink()
            or not target.is_file()
            or target.stat().st_size != g.SIZE * 48
            or digest(target) != item["record"]["state_sha256"]
        ):
            raise ValueError("Different coordinates or forces")
        wanted.add(label)
    if {x.relative_to(folder).as_posix() for x in folder.rglob("*")} != wanted:
        raise ValueError("Unexpected single-cycle file")
    return doc


def trial(job):
    args, i, drawing, profile, fields, limits = job
    gear = geometry(drawing, i, fields)
    key = g.name(drawing, i)
    if args.level:
        return s.trial((args, key, gear, task.LEVELS[args.level], profile, fields, limits))
    reverse = args.mode == "repeat"
    target = args.root / PASSES[int(reverse)] / key
    if target.is_symlink():
        raise ValueError("Unexpected trial link")
    if not target.exists():
        with TemporaryDirectory(dir=target.parent, prefix="solving-") as tmp:
            folder = Path(tmp)
            row = dict(
                plan=args.plan,
                name=key,
                level=g.LEVEL,
                magnitude=g.N,
                **simulate(folder, gear, args.library),
            )
            g.one(row, profile, fields, limits)
            rig.save(folder / "record.json", encode(row))
            inspect(folder, key, args.plan)
            folder.rename(target)
    row = inspect(target, key, args.plan)
    g.one(row, profile, fields, limits)
    if reverse and row != inspect(args.root / PASSES[0] / key, key, args.plan):
        raise ValueError("Changed repeat")
    print(args.mode, "service", i, key[:10], flush=True)
    return key


def sweep(args, drawing, profiles, old, selected):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed AIREBO engine")
    start, stop = args.start, args.end if args.end is not None else len(selected)
    if not 0 <= start < stop <= len(selected) or args.level and (start or args.end is not None):
        raise ValueError("Specify disjoint ranges only in the single-cycle screen")
    work = selected[start:stop]
    reverse = args.mode == "repeat"
    rig.accessible(args.root, False, args.reserve_gb)
    folder = args.root / args.level if args.level else args.root
    rig.accessible(folder, False, args.reserve_gb)
    rig.accessible(folder / PASSES[int(reverse)], False, args.reserve_gb)
    rig.f.budget(folder, args.reserve_gb, (16_000_000 if args.level else 2_000_000) * len(work))
    # Concurrent disjoint ranges share the same immutable plan.
    try:
        rig.save(folder / "plan.sha256", args.plan.encode())
    except FileExistsError:
        op.write_once(folder / "plan.sha256", args.plan.encode(), True)
    expected = {g.name(drawing, i) for i in work}
    first = folder / "first"
    if reverse and (
        first.is_symlink()
        or not first.is_dir()
        or any((first / k).is_symlink() or not (first / k).is_dir() for k in expected)
    ):
        raise ValueError("Need the first set before a repeat")
    jobs = [
        (args, i, drawing, profiles[g.name(drawing, i)], old["fields"], old["limits"])
        for i in op.ranges(work, reverse)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(trial, jobs)) != expected:
            raise ValueError("Incomplete trial pass")


def collect(root, pin, profiles):
    if root.is_symlink() or {p.name for p in root.iterdir()} != {"plan.sha256", *PASSES}:
        raise ValueError("Need the repeated screen")
    op.write_once(root / "plan.sha256", pin.encode(), True)
    rows = {}
    for tag in PASSES:
        folder = root / tag
        if folder.is_symlink() or {q.name for q in folder.iterdir()} != set(profiles):
            raise ValueError("Wrong trial inventory")
        for k in profiles:
            row = inspect(folder / k, k, pin)
            if encode(rows.setdefault(k, row)) != encode(row):
                raise ValueError("Mismatched single-cycle repeat")
    return rows


def header(picks):
    return dict(
        rules=task.RULES,
        inventory=PLAN,
        players=picks,
        service=SERVICE,
        runner=digest(Path(__file__)),
        grader=digest(Path(g.__file__)),
        engine=p.original.LIBRARY,
    )


def initial(picks, data, rows):
    drawing, report, profiles, old = data
    return dict(
        version="return-exchange-screen-1",
        **header(picks),
        raw=digest(SCREEN),
        **g.screen(drawing, report, picks, profiles, rows, old["fields"], old["limits"]),
    )


def selection(picks, pin, data):
    if FIRST.is_symlink() or digest(FIRST) != pin:
        raise ValueError("Need the committed shortlist")
    original = op.archive(SCREEN, None, False)
    first = initial(picks, data, original)
    op.write_once(FIRST, encode(first), True)
    return first, original


def report(picks, pin, drawing, first, first_rows, profiles, old, rows):
    baseline = json.loads(s.OUT.read_bytes())
    result = g.complete(
        drawing, first, first_rows, baseline, pin, profiles, rows, old["fields"], old["limits"]
    )
    return dict(version="return-exchange-1", **header(picks), screen=pin, raw=digest(RAW), **result)


def run(args):
    data = inputs(args.picks)
    drawing, _, profiles, old = data
    full = args.stage == "final"
    if full:
        first, start = selection(args.picks, args.screen, data)
        selected = first["finalists"]
        profiles = {g.name(drawing, i): profiles[g.name(drawing, i)] for i in selected}
    else:
        selected = list(range(task.TOTAL))
    args.plan = args.screen if full else args.picks
    if args.mode != "check":
        rig.accessible(args.root, args.mode not in ("measure", "repeat"), args.reserve_gb)
    args.root = args.root / args.stage
    if args.mode in ("measure", "repeat"):
        return sweep(args, drawing, profiles, old, selected)
    recording = args.mode == "record"
    out, raw = (OUT, RAW) if full else (FIRST, SCREEN)
    if recording:
        if any(path.exists() or path.is_symlink() for path in (out, raw)):
            raise ValueError("Need fresh outputs")
        rig.f.budget(out.parent, args.output_reserve_gb, 2 * op.LIMIT)
    measured = None
    if args.mode != "check":
        if full:
            info = dict(torques=task.LEVELS, profiles=profiles)
            measured = s.collect(args.root, info, args.plan)
        else:
            measured = collect(args.root, args.plan, profiles)
    rows = op.archive(raw, measured, recording)
    result = (
        report(args.picks, args.screen, drawing, first, start, profiles, old, rows)
        if full
        else initial(args.picks, data, rows)
    )
    op.write_once(out, encode(result), not recording)
    print(digest(out), result["primary"] if full else result["counts"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "final"))
    cli.add_argument("mode", choices=("measure", "repeat", "record", "verify", "check"))
    cli.add_argument("--picks", required=True)
    cli.add_argument("--screen")
    cli.add_argument("--level", choices=s.a.LEVELS)
    cli.add_argument("--root", type=Path, default=inventory.ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    measuring = args.mode in ("measure", "repeat")
    if (
        (args.stage == "final") != bool(args.screen)
        or (measuring and args.stage == "final") != bool(args.level)
        or (args.start or args.end is not None)
        and (not measuring or args.stage == "final")
    ):
        cli.error(
            "Choose --screen for final, --level for final measurements and ranges only for the first test"
        )
    run(args)


if __name__ == "__main__":
    main()
