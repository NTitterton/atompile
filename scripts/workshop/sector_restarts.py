"""Second path to zero for both members of each planned free-rim comparison.

Start from the same twelve drawings. Use the simple graph solver for the
initial zero only, then use the projected metric for a final zero and eight
load probes. Preserve the unfinished calculation as a separate state.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile.fetch import digest

if __package__:
    from . import sector_flex as lab
else:
    import sector_flex as lab

p = lab.probe
SPEC = Path("configs/sector-restarts.json")
PIN = "81d7c193801e10d2b749516d87faf970290e32ec4248ff0094fcb3e9df3f7ebd"
SPRINGS = "1039a9f6f5468f24487b34d0bb4c44c50516b0e50a1166ad74b953b6b39b17a0"
FOLDER = Path("runs/sector-restarts")
CALIBRATION = Path("reports/sector-minima.json")
AUDIT = Path("reports/sector-restarts-audit.json")
RESULTS = Path("reports/sector-restarts.json")
ARMS = ("parent", "A")
encode = lab.panel.data.c.encode


def conditions():
    if digest(SPEC) != PIN:
        raise ValueError("Changed sensitivity check")
    spec = json.loads(SPEC.read_bytes())
    if (
        spec["edit"] != ARMS[1]
        or spec["drawings"] != 12
        or spec["comparisons"] != 12
        or spec["target_ppm"] != lab.score.TARGET
        or digest(CALIBRATION) != spec["calibration"]
    ):
        raise ValueError("Different calibration or sample")
    cfg, fixed, base = lab.conditions(spec["protocol"], spec["choices"], SPRINGS)
    return (
        cfg,
        fixed,
        dict(
            version="sector-restart-1",
            specification=PIN,
            original=base,
            script=digest(Path(__file__)),
        ),
    )


def tasks(fixed):
    result = [job for job in lab.jobs(fixed) if job[-1] in ARMS]
    if len(result) != 12 or len({job[0] for job in result}) != 12:
        raise ValueError("Unexpected sector restart set")
    return result


def keys(arcs):
    if (
        len(arcs) != 2
        or any(type(j) is not int or not 0 <= j < 8 for j in arcs)
        or (arcs[1] - arcs[0]) % 8 != 4
    ):
        raise ValueError("Expected two opposite arcs")
    return [
        ("graph", arcs[0], 0),
        ("zero", arcs[0], 0),
        *((f"{j}.{load}", j, load) for j in arcs for load in lab.score.LOADS[1:]),
    ]


def point_list(rotor, arcs, read):
    """Only the two zero-load calculations are sequential."""
    first = p.model.Fixture.build(rotor, arcs[0])
    frames = {j: p.model.Fixture.build(rotor, j) for j in arcs}
    for frame in frames.values():
        for name in ("hub", "x", "z", "order", "bonds"):
            if not np.array_equal(getattr(frame, name), getattr(first, name)):
                raise ValueError("Changed site order or support")
    coarse, metric = first.metric(), p.scale.metric(first)
    rows = {}
    y = None
    completion = None
    failure = None
    for name, j, load in keys(arcs):
        try:
            pos, rec = read(name, frames[j], coarse if name == "graph" else metric, y, load)
        except ValueError as err:
            if str(err) not in lab.FAILURES:
                raise
            failure = str(err)
            break
        if rec["nominal_pN_nm"] != load:
            raise ValueError("Wrong load")
        if name == "graph":
            y = pos
        if name == "zero":
            y = pos
            completion = dict(
                shift=rec["shift"],
                maximum_A=rec["max_departure_A"],
                drop_eV=rows["graph"]["energy_eV"] - rec["energy_eV"],
            )
            rec = dict(rec, shift=0.0, max_departure_A=0.0)
        rows[name] = rec
    return dict(count=len(first.z), rows=rows, finish=completion, failure=failure)


def experiment(args):
    root, library, repeat, (uid, menu, q, arm) = args
    folder = root / uid
    if folder.is_symlink() or repeat and not folder.is_dir():
        raise ValueError("Missing original state directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    rotor = lab.panel.rotor(menu, arm)
    sim = p.rig.Simulator.local()

    def read(name, frame, metric, start, load):
        pos, row = p.original.reading(
            sim, library, frame, metric, start, load, folder / (name + ".bin"), repeat
        )
        print("state", uid, name, flush=True)
        return pos, row

    item = point_list(rotor, q["arcs"], read)
    item.update(id=q["id"], arm=arm, carbon_sha256=q["shapes"][arm], pair_mDa=menu["pair_mDa"])
    target = root / (uid + ".json")
    if repeat and not target.is_file():
        raise ValueError("Missing original record")
    p.rig.save(target, encode(item))
    return digest(target)


def run(args):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Different force build")
    _, fixed, header = conditions()
    jobs = tasks(fixed)
    marker = lab.new_or_repeat(args)
    inputs = args.root / "INPUTS.json"
    complete = args.root / "PASS.json"
    if args.verify and (not inputs.is_file() or not complete.is_file()):
        raise ValueError("Missing original results")
    p.rig.save(inputs, encode(header))
    requests = [(args.root, args.library, args.verify, job) for job in jobs]
    done = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for job, stamp in zip(jobs, pool.map(experiment, requests), strict=True):
            done[job[0]] = stamp
            print("verified" if args.verify else "recorded", len(done), "of", len(jobs), flush=True)
    p.rig.save(complete, encode(done))
    if args.verify:
        p.rig.save(marker, encode(lab.label(done)))
    return lab.label(done)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=FOLDER)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--workers", type=int, default=1)
    op = cli.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    print(run(cli.parse_args()))


if __name__ == "__main__":
    main()
