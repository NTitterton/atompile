"""Run and repeat the two-cycle fixture on every smallest-diameter H16 rotor."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile import regrow_results as score
from nanollm.workshop import small_rim as d

if __package__:
    from . import regrow_response as solver
else:
    import regrow_response as solver

rig = solver.rig
ROOT = Path("runs/small-rim-states")
LIMIT = 6_000_000
LIBRARY = solver.old.LIBRARY


def entrants(plan, cfg):
    """The file prefix identifies a fixture only. The folder identifies the drawing."""
    result = {}
    reference = d.settings()["reference_mask"]
    for uid, row in plan["drawings"].items():
        if row["mask"] == reference:
            continue
        name = row["name"]
        key = name if name in cfg["bodies"] else "updated-240317"
        result[uid] = dict(key=key, atoms=row["follower_atoms"], follower=row["follower"])
    if len(result) != plan["new_cycles"] or len({a["follower"] for a in result.values()}) != len(
        result
    ):
        raise ValueError("Incomplete new rim inventory")
    return result


def headers(planpin, library):
    plan = d.sealed(planpin)
    cfg, _ = rig.inputs()
    if d.digest(library) != LIBRARY or d.digest(Path(rig.__file__)) != solver.old.SOLVER:
        raise ValueError("Use the original compliance engine")
    return cfg, dict(
        version="small-rim-cycles-v1",
        protocol=d.PIN,
        plan=planpin,
        solver=rig.header(LIBRARY),
        drawings=entrants(plan, cfg),
        script=d.digest(Path(__file__)),
        cycle=d.digest(Path(solver.__file__)),
        grade=d.digest(Path(score.__file__)),
    )


def trial(args, cfg, uid, desc, rotor):
    if d.f.signature(rotor) != desc["follower"] or len(rotor.atoms) != desc["atoms"]:
        raise ValueError("Different drawing")
    folder = args.root / uid
    rig.accessible(folder, args.verify, args.state_reserve_gb)
    return solver.cycle(
        rig.Simulator.local(), args.library, cfg, desc["key"], rotor, folder, args.verify
    )


def worker(request):
    return trial(*request)


def report(cfg, header, trials):
    if set(trials) != set(header["drawings"]):
        raise ValueError("Missing drawing")
    grades = {}
    for uid, trial in trials.items():
        if trial["failure"] is not None and trial["failure"] not in solver.FAILURES:
            raise ValueError("Unrecognized numerical failure")
        grades[uid] = score.assess(cfg, trial)
    return dict(
        **header,
        judgments=grades,
        points=sum(len(v["readings"]) for v in trials.values()),
        payload=hashlib.sha256(d.c.encode(trials)).hexdigest(),
    )


def read(path):
    if path.is_symlink() or path.stat().st_size > LIMIT:
        raise ValueError("Unexpected cycle archive")
    with gzip.open(path, "rb") as f:
        data = f.read(LIMIT + 1)
    if len(data) > LIMIT or d.c.encode(json.loads(data)) != data:
        raise ValueError("Bad cycle archive")
    return json.loads(data)


def store(out, path, note, trials, verify):
    raw = d.c.encode(trials)
    if len(raw) > LIMIT or hashlib.sha256(raw).hexdigest() != note["payload"]:
        raise ValueError("Mismatched or excessive trials")
    if not verify:
        if out.exists() or path.exists() or out.resolve() == path.resolve():
            raise ValueError("Use fresh destinations")
        rig.save(path, gzip.compress(raw, mtime=0))
        rig.save(out, (json.dumps(note, allow_nan=False, indent=2) + "\n").encode())
    if out.is_symlink() or d.c.encode(d.read(out)) != d.c.encode(note) or read(path) != trials:
        raise ValueError("Different stored load cycle")


def run(args):
    cfg, header = headers(args.plan, args.library)
    if any(p.is_symlink() or p.exists() != args.verify for p in (args.out, args.traces)):
        raise ValueError("Fresh output or both prior files required")
    rig.accessible(args.root, args.verify, args.state_reserve_gb)
    d.f.budget(args.root, args.state_reserve_gb, len(header["drawings"]) * 5_500_000)
    for p in (args.out, args.traces):
        d.f.budget(p.parent, args.reserve_gb, LIMIT * 2)
    rigs, _ = d.fleet()
    requests = [
        (args, cfg, uid, q, rigs[uid]["fixed"].machine.follower)
        for uid, q in header["drawings"].items()
    ]
    trials = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for uid, result in zip(header["drawings"], pool.map(worker, requests), strict=True):
            trials[uid] = result
            print(
                "checked" if args.verify else "recorded",
                len(trials),
                "of",
                len(requests),
                flush=True,
            )
    note = report(cfg, header, trials)
    store(args.out, args.traces, note, trials, args.verify)
    print("cycles", d.digest(args.out))


def common(parser):
    parser.add_argument("--plan", required=True)
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--state-reserve-gb", type=float, default=10)
    p.add_argument("--out", type=Path, default=d.CYCLES)
    p.add_argument("--traces", type=Path, default=d.TRACES)
    run(p.parse_args())


if __name__ == "__main__":
    main()
