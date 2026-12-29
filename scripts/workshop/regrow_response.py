"""Measure every distinct locked Regrow finalist with the original rigid rim."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import regrow_paths as tape
from atompile import regrow_results as results
from atompile.fetch import digest

if __package__:
    from . import lighter_response as old
else:
    import lighter_response as old

r = tape.r
rig = old.rig
PROOF = Path("reports/regrow-replay.json")
FOLDER = Path("runs/regrow-states")
FAILURES = (
    "Outside small-rotation fixture",
    "Invalid force or energy",
    "Excessive displacement or invalid coordinates",
    "Non-finite state",
    "Non-finite energy",
    "Non-finite energy or force",
    "Invalid force evaluation",
    "Atoms moved during static measurement",
)


def verified(choices, replay):
    """Check the complete histories and require an exact model replay."""
    _, receipt, obs = tape.read(choices)
    if digest(PROOF) != replay:
        raise ValueError("Need a verified replay")
    data = r.read(PROOF)
    if (
        data["version"] != "regrow-replay-1"
        or data["history"] != receipt["history"]
        or data["model"] != tape.MODEL
        or data["choices"] != choices
        or data["chain"] != receipt["decoder"]["chain"]
        or data["inputs"]["rows"] != len(obs)
        or data["inputs"]["tokens"] != receipt["cost"]["computed"]["tokens"]
        or data["logits"] != 92 * len(obs)
        or data["restricted_choices"] != 13 * len(obs)
        or data["source"] != receipt["decoder"]["language"]["source"]
    ):
        raise ValueError("Incomplete replay")
    return receipt


def part(record):
    rotor = r.restore(record)
    if old.supports(rotor) != old.supports(r.c.stock()[1].base):
        raise ValueError("Fixture changed")
    return rotor


def inventory(receipt):
    start = r.read(r.ROOT)["starts"]
    prior = r.read(Path("reports/lighter-response.json"))
    out = {}
    for uid, entry in sorted(receipt["finalists"].items()):
        name, body = entry["source"], entry["body"]
        parent = start[name]
        if (
            body["carbon_sha256"] != uid
            or uid != r.c.stamp(body["body_carbons"])
            or body["counts"] != parent["counts"]
            or body["pair_mDa"] != parent["pair_mDa"]
        ):
            raise ValueError("Mass, composition or drawing changed")
        rotor = part(body)
        before, after = map(set, [parent["body_carbons"], body["body_carbons"]])
        if len(after - before) != len(before - after):
            raise ValueError("Changed site count")
        out[uid] = dict(
            source=name,
            key=prior["drawings"][name]["source"],
            pair_mDa=body["pair_mDa"],
            atoms=len(rotor.atoms),
            changed=len(before - after),
            policies=entry["policies"],
        )
    if not 1 <= len(out) <= len(r.m.ALL) * len(r.m.STARTS):
        raise ValueError("Unexpected number of finalists")
    return out


def conditions(choices, replay):
    cfg, _ = rig.inputs()
    study = verified(choices, replay)
    prior = r.read(Path("reports/lighter-response.json"))
    header = rig.header(old.LIBRARY)
    if prior["solver"] != header or digest(Path(rig.__file__)) != old.SOLVER:
        raise ValueError("Different compliance fixture")
    return (
        cfg,
        study,
        dict(
            version="regrow-static-1",
            choices=choices,
            replay=replay,
            solver=header,
            script=digest(Path(__file__)),
            scoring=digest(Path(results.__file__)),
            drawings=inventory(study),
        ),
    )


def cycle(sim, path, cfg, name, rotor, folder, verify):
    """Continue through all signed loads. A numerical exception keeps its prefix."""
    fields = rig.initial.fixture(rotor)
    hub = r.c.radii(rotor.atoms.xyz) <= cfg["hub_A"]
    order = np.r_[np.flatnonzero(hub), np.flatnonzero(~hub)]
    rig.check(fields, order, rotor)
    frame = rig.model.field(fields)
    previous = frame.zeros()
    base = None
    rows = []
    failure = None
    for i in range(len(cfg["load_pN_nm"])):
        try:
            previous, base, row = rig.measure(
                sim, path, frame, fields, order, name, cfg, i, previous, base, folder, verify
            )
        except ValueError as err:
            if str(err) not in FAILURES:
                raise
            failure = str(err)
            break
        rows.append(row)
        print("verified" if verify else "measured", folder.name[:12], len(rows), flush=True)
    return dict(failure=failure, readings=rows)


def worker(request):
    args, cfg, name, body = request
    folder = args.root / body["carbon_sha256"]
    rig.accessible(folder, args.verify, args.state_reserve_gb)
    return cycle(rig.Simulator.local(), args.library, cfg, name, part(body), folder, args.verify)


def summary(cfg, header, trials):
    if set(trials) != set(header["drawings"]):
        raise ValueError("Incomplete drawing list")
    prior = r.read(Path("reports/lighter-response.json"))
    grades = {}
    for uid, trial in trials.items():
        if trial["failure"] is not None and trial["failure"] not in FAILURES:
            raise ValueError("Unexpected solver failure")
        name = header["drawings"][uid]["source"]
        if (
            uid == prior["drawings"][name]["carbon_sha256"]
            and trial["readings"] != prior["readings"][name]
        ):
            raise ValueError("Reference did not repeat")
        grades[uid] = results.assess(cfg, trial)
    return dict(**header, trials=trials, judgments=grades)


def run(args):
    if args.out.is_symlink() or args.record == args.out.exists():
        raise ValueError("Choose a fresh output or verify a saved one")
    if digest(args.library) != old.LIBRARY:
        raise ValueError("Different LAMMPS library")
    cfg, receipt, header = conditions(args.choices, args.replay)
    rig.accessible(args.root, args.verify, args.state_reserve_gb)
    drawings = header["drawings"]
    rig.f.budget(args.root, args.state_reserve_gb, len(drawings) * 5_000_000)
    rig.f.budget(args.out.parent, args.reserve_gb, 4_000_000)
    calls = [
        (args, cfg, x["key"], receipt["finalists"][uid]["body"]) for uid, x in drawings.items()
    ]
    trials = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for uid, trial in zip(drawings, pool.map(worker, calls), strict=True):
            trials[uid] = trial
            print("drawing", len(trials), "of", len(calls), flush=True)
    doc = summary(cfg, header, trials)
    rig.save(args.out, (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(args.out, digest(args.out))


def identities(p):
    p.add_argument("--choices", required=True)
    p.add_argument("--replay", required=True)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    identities(p)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--root", type=Path, default=FOLDER)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--state-reserve-gb", type=float, default=10)
    p.add_argument("--out", type=Path, default=r.LOADED)
    run(p.parse_args())


if __name__ == "__main__":
    main()
