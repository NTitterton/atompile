"""Evolve four-axis load paths and commit the strongest bodies at five mass limits."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import path_search as s

if __package__:
    from . import opposed_loads as op
else:
    import opposed_loads as op

encode = s.c.encode


def evidence():
    s.settings()
    op.locked(s.OLD)
    return dict(
        version="load-paths-plan-1",
        rules=s.PIN,
        parent=s.OLD,
        runner=digest(Path(__file__)),
        source={
            Path(m.__file__).name: digest(Path(m.__file__))
            for m in (s, s.spring, s.edit, s.c, s.spring.sectors, s.spring.v)
        },
    )


def run_one(item):
    root, arm, seed, verify, pins = item
    path = root / f"{arm}.{seed}.json"
    if path.is_symlink() or verify and not path.is_file():
        raise ValueError("Invalid search path")
    run = s.propose(arm, seed, progress=True)
    s.validate(run)
    raw = encode(dict(run=run, pins=pins))
    if len(raw) > s.CAP:
        raise ValueError("Search file too large")
    op.write_once(path, raw, verify)
    return path.name, digest(path)


def search(args, pins):
    reverse = args.mode == "repeat"
    op.rig.accessible(args.root, reverse, args.reserve_gb)
    op.rig.f.budget(args.root, args.reserve_gb, s.CAP)
    if (args.root / "complete").is_symlink() or (args.root / "complete").exists():
        raise ValueError("Already verified")
    items = [(args.root, a, n, reverse, pins) for a, n in op.ranges(s.JOBS, reverse)]
    manifest = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for tag, pin in pool.map(run_one, items):
            print(args.mode, tag, pin, flush=True)
            manifest[tag] = pin
    if reverse:
        op.write_once(args.root / "complete", encode(manifest), False)


def gather(root, pins):
    files = {f"{arm}.{seed}.json" for arm, seed in s.JOBS}
    if root.is_symlink() or {p.name for p in root.iterdir()} != files | {"complete"}:
        raise ValueError("Expected six complete searches")
    complete = root / "complete"
    if complete.is_symlink() or not complete.is_file() or complete.stat().st_size > 4096:
        raise ValueError("Missing verification")
    hashes = json.loads(complete.read_bytes())
    if set(hashes) != files:
        raise ValueError("Missing job")
    histories = {}
    for name in sorted(files):
        path = root / name
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > s.CAP
            or digest(path) != hashes[name]
        ):
            raise ValueError("Changed search")
        q = json.loads(path.read_bytes())
        if q["pins"] != pins:
            raise ValueError("Different search sources")
        histories[path.stem] = q["run"]
    return histories


def archive(entries, record):
    file = s.HISTORY
    if file.is_symlink() or record and file.exists():
        raise ValueError("Expected a fresh archive")
    if record:
        data = encode(entries)
        if len(data) > s.CAP:
            raise ValueError("Archive too large")
        op.write_once(file, gzip.compress(data, mtime=0), False)
    if not file.is_file() or file.stat().st_size > s.CAP:
        raise ValueError("Invalid archive")
    with gzip.open(file, "rb") as stream:
        data = stream.read(s.CAP + 1)
    if (
        len(data) > s.CAP
        or encode(runs := json.loads(data)) != data
        or entries is not None
        and runs != entries
    ):
        raise ValueError("Changed histories")
    return runs


def recover(row):
    driver, body = s.c.stock()
    ids = row["removed"]
    variant = body.build(ids)
    geom = op.five_loads
    key = s.c.stamp(ids)
    mesh = geom.parts.Mesh(driver, variant.part)
    d = geom.describe(geom.Rig(key, mesh))
    if (
        key != row["carbon_sha256"]
        or row["mass_mDa"] != d["mass_mDa"]
        or len(variant.caps) != row["caps"]
    ):
        raise ValueError("Changed structure")
    return d, variant.part


def rotated(part):
    m = s.spring
    net = m.Network.build(part)
    target = m.combinations(net.x, True)
    k, _ = m.sectors.equilibrium(net.x, net.first, net.second, target)
    return [round(float(x), 8) for x in k]


def finalists(source, runs):
    proposed, slots, stats = s.nominees(runs)
    if not proposed:
        raise ValueError("No eligible bodies")
    old = op.locked(s.OLD)
    roster, gears, transfer = {}, {}, {}
    base = old["roster"]["reference"]
    for key, entry in proposed.items():
        geo, part = recover(entry)
        if any(geo[k] != base[k] for k in ("envelope_A", "diameters_A", "driver")):
            raise ValueError("Changed envelope")
        response = op.spring(part)["stiffness_A2"]
        if not np.allclose(
            entry["k_A2"], [response[k] for k in op.api.PAIRS], atol=6e-9, rtol=1e-10
        ):
            raise ValueError("Independent spring calculation disagrees")
        roster[key] = geo
        gears[key] = part
        transfer[key] = rotated(part)
    if op.fixtures(gears) != old["fields"]:
        raise ValueError("Changed load sites")
    return dict(
        **source,
        search=digest(s.HISTORY),
        nominees=proposed,
        roster=roster,
        slots=slots,
        by_seed=stats,
        rotated_A2=transfer,
    )


def locked(sha):
    q = op.cycles.s.validate(s.PLAN, sha)
    if (
        any(q[k] != v for k, v in evidence().items())
        or s.HISTORY.is_symlink()
        or digest(s.HISTORY) != q["search"]
    ):
        raise ValueError("Changed nomination")
    return q


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("search", "repeat", "pack", "check"))
    cli.add_argument("--root", type=Path, default=s.ROOT / "search")
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    g = cli.add_mutually_exclusive_group()
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if (args.mode == "pack") != (args.record or args.verify):
        cli.error("Specify --record or --verify for pack")
    pins = evidence()
    if args.mode in ("search", "repeat"):
        search(args, pins)
        return
    if args.record:
        op.rig.f.budget(s.PLAN.parent, args.output_reserve_gb, 2 * s.CAP)
        if s.PLAN.is_symlink() or s.PLAN.exists():
            cli.error("Use an unused result path")
    runs = archive(gather(args.root, pins) if args.mode == "pack" else None, args.record)
    doc = finalists(pins, runs)
    op.write_once(s.PLAN, encode(doc), not args.record)
    print(len(doc["roster"]), digest(s.PLAN))


if __name__ == "__main__":
    main()
