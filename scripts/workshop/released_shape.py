"""Recover the full states of five named historical trials and compare their releases."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import released_shape as shape
from atompile.fetch import digest

if __package__:
    from . import load_steps as ls
else:
    import load_steps as ls

OUT = Path("reports/released-shape.json")
RAW = Path("reports/released-shape.json.gz")


def inputs(cfg):
    for path, pin in ((ls.OUT, cfg["source"]), (ls.RAW, cfg["states"])):
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Different published trajectories")
    report = json.loads(ls.OUT.read_bytes())
    old = ls.op.archive(ls.RAW, None, False)
    hashes = shape.expected(cfg, old)
    if (
        report["raw"] != cfg["states"]
        or report["engine"] != cfg["engine"]
        or report["runner"] != digest(Path(ls.__file__))
    ):
        raise ValueError("Unexpected load experiment")
    for name in shape.labels(cfg):
        pace, tag = name.split(".")
        end = report["results"][cfg["gear"]][pace][tag]
        flags = end["back"]["passes"]
        if (
            end["hashes"][-2:] != [hashes[name + ".on"], hashes[name]]
            or not flags
            or any(x != (name in cfg["controls"]) for x in flags)
        ):
            raise ValueError("Wrong trajectory or control status")
    return old, hashes


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def geometry(gear, cfg):
    def array(values, dtype):
        return encode(np.ascontiguousarray(values, dtype=dtype).tobytes())

    row = dict(
        numbers=array(gear.atoms.numbers, "u1"),
        xyz=array(gear.atoms.xyz, "<f8"),
        bonds=array(gear.bonds, "<u2"),
    )
    shape.drawing(row, cfg)
    return row


def prepare(cfg, args):
    args.library = args.library.resolve(strict=True)
    if not args.library.is_file() or digest(args.library) != cfg["engine"]:
        raise ValueError("Expected the previously measured LAMMPS library")
    gears, info, refs, _ = ls.inputs()
    name = cfg["gear"]
    part = gears[name]
    geometry(part, cfg)
    return part, refs[name], info["limits"]


def read(path, pin, n):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != n * 48
        or digest(path) != pin
    ):
        raise ValueError("Different recovered endpoint")
    return path.read_bytes()


def measure(args, cfg, old, hashes, gear, ref, limits):
    ls.rig.accessible(args.root, False, args.reserve_gb)
    sim = ls.rig.Simulator.local()
    n = cfg["atoms"]

    def save(name, path):
        ls.rig.save(args.root / (name + ".bin"), read(path, hashes[name], n))

    with TemporaryDirectory(dir=args.root) as directory:
        folder = Path(directory)
        zero, start, metric = ls.read_start(sim, args, gear, folder, ref)
        save("zero", folder / "zero.bin")
        for name in shape.labels(cfg):
            pace, tag = name.split(".")
            on, release = (args.root / (key + ".bin") for key in (name + ".on", name))
            if on.exists() and release.exists():
                read(on, hashes[name + ".on"], n)
                read(release, hashes[name], n)
                continue
            pair, sign = next(
                (k, s) for k, s in ls.original.a.AXES if ls.original.a.key(k, s) == tag
            )
            group = folder / name
            group.mkdir()
            trial = ls.attempt(
                sim,
                args,
                gear,
                metric,
                (zero["record"], start),
                pair,
                sign,
                group,
                ls.test.STEPS[pace],
                limits,
            )
            expected = old[ls.key(cfg["gear"], pace)]["directions"][tag]
            if ls.encode(trial) != ls.encode(expected):
                raise ValueError("Changed state along the historical path")
            for q in trial["points"]:
                read(group / f"{q['load']}.bin", q["entry"]["record"]["state_sha256"], n)
            load = trial["points"][-1]["load"]
            save(name + ".on", group / f"{load}.bin")
            save(name, group / f"{load}.off.bin")
            print(name, len(trial["points"]), "load levels and release matched", flush=True)


def collect(args, cfg, hashes, part):
    if args.root.is_symlink() or not args.root.is_dir():
        raise ValueError("Missing recovered states")
    states = {
        k: encode(read(args.root / (k + ".bin"), pin, cfg["atoms"])) for k, pin in hashes.items()
    }
    return dict(states=states, drawing=geometry(part, cfg))


def summary(cfg, old, payload):
    return dict(
        version=cfg["version"],
        plan=shape.PIN,
        gear=cfg["gear"],
        source=cfg["source"],
        runner=digest(Path(__file__)),
        analysis=digest(Path(shape.__file__)),
        raw=digest(RAW),
        **shape.grade(cfg, payload, old),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", "measure", "record", "verify", "check"))
    parser.add_argument("--root", type=Path, default=Path("runs/released-shape"))
    parser.add_argument("--library", type=Path, default=ls.rig.stationary.SHARED)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args()
    cfg = shape.plan()
    old, hashes = inputs(cfg)
    data = None
    if args.mode != "check":
        gear, ref, limits = prepare(cfg, args)
        if args.mode == "inputs":
            print(cfg["gear"], cfg["atoms"], len(hashes), shape.PIN)
            return
        if args.mode == "measure":
            measure(args, cfg, old, hashes, gear, ref, limits)
            return
        data = collect(args, cfg, hashes, gear)
    create = args.mode == "record"
    if any(p.is_symlink() or (create and p.exists()) for p in (OUT, RAW)):
        raise ValueError("Need fresh results")
    if create:
        ls.rig.f.budget(OUT.parent, args.output_reserve_gb, ls.op.LIMIT * 2)
        shape.grade(cfg, data, old)
    payload = ls.op.archive(RAW, data, create)
    result = summary(cfg, old, payload)
    ls.op.write_once(OUT, ls.encode(result), not create)
    print(digest(OUT), result["comparison"]["shared"], result["comparison"]["within_misses_A"])


if __name__ == "__main__":
    main()
