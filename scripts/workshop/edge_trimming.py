"""Propose and recheck the short-chain cuts before testing with flexible atoms."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import edge_trimming as study

if __package__:
    from . import path_search as original
else:
    import path_search as original

s, api, op, encode = study.s, study.api, original.op, original.encode


def evidence():
    cfg = study.settings()
    plan = original.locked(cfg["parent"])
    previous = op.cycles.s.validate(s.RESULT, cfg["previous"])
    if (
        previous["methods"]["free"]["lightest"] != [api.BASE]
        or previous["plan"] != cfg["parent"]
        or api.first(plan)["mass_mDa"] != previous["methods"]["free"]["mass_mDa"]
    ):
        raise ValueError("Different earlier winner")
    return plan, dict(
        version="edge-trimming-plan-1",
        parent=cfg["parent"],
        previous=cfg["previous"],
        rules=api.RULES,
        runner=digest(Path(__file__)),
        source={
            m.__name__: digest(Path(m.__file__))
            for m in (original, study, api, api.previous, study.p, s.spring, s.c, s)
        },
    )


def work(a, plan, config):
    reverse = a.mode == "repeat"
    folder = a.root / a.path
    op.rig.accessible(a.root, reverse, a.reserve_gb)
    op.rig.accessible(folder, reverse, a.reserve_gb)
    op.rig.f.budget(folder, a.reserve_gb, study.LIMIT)
    op.write_once(folder / "input.json", encode(config), reverse)

    def save(row):
        op.write_once(folder / f"step-{row['step']:02d}.json", encode(row), reverse)

    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
        rows = study.explore(plan, a.path, pool.map, reverse, keep=save)
    summary, _ = study.check(plan, a.path, rows)
    proof = encode(dict(count=len(rows), summary=summary))
    op.write_once(folder / "path.json", proof, reverse)
    if reverse:
        op.write_once(folder / "repeated.json", proof, False)


def collect(root, config, old):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(api.PLANS):
        raise ValueError("Expected both completed searches")
    searches = {}
    for key in api.PLANS:
        folder = root / key
        path = folder / "path.json"
        if folder.is_symlink() or any(
            p.is_symlink() or not p.is_file() or p.stat().st_size > study.LIMIT
            for p in folder.iterdir()
        ):
            raise ValueError("Invalid search folder")
        op.write_once(folder / "input.json", encode(config), True)
        done = json.loads(path.read_bytes())
        n = done["count"]
        if type(n) is not int or not 1 <= n <= api.DEPTH:
            raise ValueError("Invalid path length")
        files = [f"step-{i:02d}.json" for i in range(n)]
        if {p.name for p in folder.iterdir()} != {
            "input.json",
            "path.json",
            "repeated.json",
            *files,
        }:
            raise ValueError("Missing or extra search files")
        op.write_once(folder / "repeated.json", path.read_bytes(), True)
        rows = [json.loads((folder / file).read_bytes()) for file in files]
        if api.replay(old, key, rows)[0] != done["summary"]:
            raise ValueError("Different choice replay")
        searches[key] = rows
    return searches


def archive(searches, record):
    file = study.HISTORY
    if file.is_symlink() or record and file.exists():
        raise ValueError("Unexpected search archive")
    if record:
        data = encode(searches)
        if len(data) > study.LIMIT:
            raise ValueError("History exceeds reserve")
        op.write_once(file, gzip.compress(data, mtime=0), False)
    if not file.is_file() or file.stat().st_size > study.LIMIT:
        raise ValueError("Missing or excessive search archive")
    with gzip.open(file, "rb") as f:
        data = f.read(study.LIMIT + 1)
    if (
        len(data) > study.LIMIT
        or encode(value := json.loads(data)) != data
        or searches is not None
        and searches != value
    ):
        raise ValueError("Different recorded search")
    return value


def finalists(plan, config, searches):
    prior = original.archive(None, False)
    for policy in api.PLANS:
        study.check(plan, policy, searches[policy])
    entries = api.nominations(plan, prior, searches)
    roster, gears, rotated = {}, {}, {}
    for key, row in entries["nominees"].items():
        geo, body = original.recover(row)
        ref = plan["roster"][api.BASE]
        if any(geo[k] != ref[k] for k in ("envelope_A", "diameters_A", "driver")):
            raise ValueError("Changed envelope")
        answers = op.spring(body)["stiffness_A2"]
        if not np.allclose(row["k_A2"], [answers[k] for k in op.api.PAIRS], atol=6e-9, rtol=1e-10):
            raise ValueError("Rebuilt equilibrium differs")
        roster[key], gears[key] = geo, body
        rotated[key] = original.rotated(body)
    if op.fixtures(gears) != op.locked(s.OLD)["fields"]:
        raise ValueError("Different force locations")
    return dict(
        **config, search=digest(study.HISTORY), **entries, roster=roster, rotated_A2=rotated
    ), gears


def locked(pin):
    plan, config = evidence()
    submitted = op.cycles.s.validate(study.PLAN, pin)
    if (
        any(submitted[k] != v for k, v in config.items())
        or study.HISTORY.is_symlink()
        or submitted["search"] != digest(study.HISTORY)
    ):
        raise ValueError("Changed selection")
    return plan, submitted


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("mode", choices=("search", "repeat", "pack", "check"))
    cmd.add_argument("--path", choices=api.PLANS)
    cmd.add_argument("--root", type=Path, default=study.ROOT / "search")
    cmd.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    for name in ("reserve-gb", "output-reserve-gb"):
        cmd.add_argument("--" + name, type=float, default=10)
    g = cmd.add_mutually_exclusive_group()
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = cmd.parse_args()
    if (args.mode == "pack") != (args.record or args.verify) or (
        args.mode in ("search", "repeat")
    ) != bool(args.path):
        cmd.error("Use --path for one search and --record or --verify for pack")
    plan, config = evidence()
    if args.path:
        work(args, plan, config)
        return
    if args.record:
        if study.PLAN.exists() or study.PLAN.is_symlink():
            raise ValueError("Use new paths")
        op.rig.f.budget(study.PLAN.parent, args.output_reserve_gb, 2 * study.LIMIT)
    rows = collect(args.root, config, plan) if args.mode == "pack" else None
    searches = archive(rows, args.record)
    result, _ = finalists(plan, config, searches)
    op.write_once(study.PLAN, encode(result), not args.record)
    print(len(result["nominees"]), "nominees", digest(study.PLAN), flush=True)


if __name__ == "__main__":
    main()
