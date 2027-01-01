"""Reload a four-cut wheel from each of its two recorded, unloaded shapes."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import second_rest as test
from atompile.fetch import digest

if __package__:
    from . import released_shape as saved
else:
    import released_shape as saved

ls = saved.ls
rig, op, encode = ls.rig, ls.op, ls.encode
OUT = Path("reports/second-rest.json")
RAW = Path("reports/second-rest.json.gz")
LIMIT = 36_000_000


def inputs(cfg):
    if (
        saved.OUT.is_symlink()
        or saved.RAW.is_symlink()
        or digest(saved.OUT) != cfg["source"]
        or digest(saved.RAW) != cfg["archive"]
    ):
        raise ValueError("Expected the original two shapes")
    ref = test.shape.plan()
    report = json.loads(saved.OUT.read_bytes())
    if (
        ref["gear"] != cfg["wheel"]
        or ref["same_A"] != cfg["same_A"]
        or ref["engine"] != ls.p.original.LIBRARY
        or report["raw"] != cfg["archive"]
        or report["plan"] != cfg["plan"]
        or report["analysis"] != digest(Path(test.shape.__file__))
        or report["runner"] != digest(Path(saved.__file__))
    ):
        raise ValueError("Changed original experiment")
    old, hashes = saved.inputs(ref)
    wheel = old[ls.key(cfg["wheel"], cfg["pace"])]
    path = wheel["directions"]["26+"]["release"]
    if (
        not report["comparison"]["shared"]
        or path["record"] is None
        or path["record"]["nominal_pN_nm"] != 0
    ):
        raise ValueError("Shifted origin not available")
    part, states = test.shape.decode(op.archive(saved.RAW, None, False), ref, hashes)
    frames = {k: states[tag] for k, tag in cfg["from"].items()}
    records = {"A": wheel["zero"]["record"], "B": path["record"]}
    test.freeze(cfg, part, frames, records)
    gears, info, _, _ = ls.inputs()
    gear = gears[cfg["wheel"]]
    saved.geometry(gear, ref)
    return gear, (part, frames, records, wheel["directions"], info)


def binary(folder, name, item, n):
    if not item or not item["record"]:
        if (folder / name).exists() or (folder / name).is_symlink():
            raise ValueError("Unexpected state")
        return None
    return saved.encode(saved.read(folder / name, item["record"]["state_sha256"], n))


def simulate(args, cfg, pair, gear, frames, records, info, folder):
    arm, tag = pair
    n = len(gear.atoms.numbers)
    engine = rig.Simulator.local()
    metric = ls.p.scale.metric(ls.p.model.Fixture.build(gear, 0))
    origin = (records[arm], frames[arm])
    if tag == "idle":
        placement = ls.original.a.op.layout("04")
        hold = op.cycles.frame(gear, placement)
        trial, _ = op.cycles.solve(
            engine, args.library, gear, hold, metric, placement, folder, "idle", 0, origin
        )
        values = [binary(folder, "idle.bin", trial, n)]
    else:
        axis, sign = next(
            (key, s) for key, s in ls.original.a.AXES if ls.original.a.key(key, s) == tag
        )
        trial = ls.attempt(
            engine,
            args,
            gear,
            metric,
            origin,
            axis,
            sign,
            folder,
            ls.test.STEPS[cfg["pace"]],
            info["limits"],
        )
        values = [binary(folder, str(q["load"]) + ".bin", q["entry"], n) for q in trial["points"]]
        values.append(
            binary(folder, str(trial["points"][-1]["load"]) + ".off.bin", trial["release"], n)
        )
    files = list(folder.iterdir())
    if len(files) != sum(x is not None for x in values) or any(
        f.is_symlink() or not f.is_file() for f in files
    ):
        raise ValueError("Unexpected state files")
    return dict(
        protocol=test.PIN,
        origin=arm,
        start=origin[0]["state_sha256"],
        test=tag,
        trial=trial,
        states=values,
    )


def one(job):
    args, cfg, name, pair, gear, basis = job
    file = args.root / args.mode / (name + ".json")
    if not file.exists():
        rig.f.budget(args.root, args.reserve_gb, 12_000_000)
        with TemporaryDirectory(dir=args.root) as path:
            _, frames, records, _, info = basis
            data = simulate(args, cfg, pair, gear, frames, records, info, Path(path))
            test.evaluate(data, cfg, pair, *basis)
            rig.save(file, encode(data))
    data = ls.read(file)
    result = test.evaluate(data, cfg, pair, *basis)
    if args.mode == "repeat" and encode(data) != encode(ls.read(args.root / "measure" / file.name)):
        raise ValueError("Different repeated trajectory")
    print(args.mode, name, result["states"], flush=True)
    return name


def sweep(args, cfg, gear, basis):
    if digest(args.library) != ls.p.original.LIBRARY:
        raise ValueError("Different LAMMPS library")
    jobs = test.pairs()
    repeat = args.mode == "repeat"
    if repeat:
        ls.original.check_folder(args.root / "measure", jobs)
    for directory in (args.root, args.root / args.mode):
        rig.accessible(directory, False, args.reserve_gb)
    rig.f.budget(args.root, args.reserve_gb, LIMIT + 12_000_000 * args.workers)
    work = [(args, cfg, name, jobs[name], gear, basis) for name in op.ranges(list(jobs), repeat)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(one, work)) != set(jobs):
            raise ValueError("Missing comparisons")
    ls.original.check_folder(args.root / args.mode, jobs)


def unpack(source):
    if source.is_symlink() or not source.is_file() or source.stat().st_size > LIMIT:
        raise ValueError("Unexpected archive")
    with gzip.open(source) as file:
        body = file.read(LIMIT + 1)
    if len(body) > LIMIT or encode(data := json.loads(body)) != body:
        raise ValueError("Expected canonical trajectories")
    return data


def results(args, cfg, basis):
    create = args.mode == "record"
    if any(x.is_symlink() or (create and x.exists()) for x in (OUT, RAW)):
        raise ValueError("Need fresh result paths")
    groups = None
    if args.mode != "check":
        groups = ls.collect(args, test.pairs())
        test.grade(cfg, groups, *basis)
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, LIMIT * 2)
        body = encode(groups)
        if len(body) > LIMIT:
            raise ValueError("Too many states")
        op.write_once(RAW, gzip.compress(body, mtime=0), False)
    raw = unpack(RAW)
    if groups is not None and encode(raw) != encode(groups):
        raise ValueError("Different trajectory archive")
    final = test.grade(cfg, raw, *basis)
    receipt = dict(
        version=cfg["version"],
        wheel=cfg["wheel"],
        protocol=test.PIN,
        source=cfg["source"],
        raw=digest(RAW),
        runner=digest(Path(__file__)),
        analysis=digest(Path(test.__file__)),
        engine=ls.p.original.LIBRARY,
        inputs=cfg["states"],
        **final,
    )
    op.write_once(OUT, encode(receipt), not create)
    print(digest(OUT), final["measured"], final["decision"]["primary"], final["decision"]["counts"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("inputs", *ls.PHASES, "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=Path("runs/second-rest"))
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    cfg = test.plan()
    gear, basis = inputs(cfg)
    if args.mode == "inputs":
        print(test.PIN, gear.atoms.numbers.size, len(test.pairs()))
    elif args.mode in ls.PHASES:
        sweep(args, cfg, gear, basis)
    else:
        results(args, cfg, basis)


if __name__ == "__main__":
    main()
