"""Measure, audit and grade the nominated reinforcements under the original fixture."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

from nanollm.workshop import reinforce as n

if __package__:
    from . import check_regrow as proof
else:
    import check_regrow as proof

old = proof.experiment
rig = old.rig
base = proof.base
r = n.r
ROOT = Path("runs/reinforced-states")


def inventory(plan):
    prior = r.read(r.LOADED)
    key = {prior["drawings"][uid]["key"] for uid in n.settings()["parents"].values()}
    if key != {"updated-240317"}:
        raise ValueError("Expected the original refresh parent")
    drawings = {}
    for uid, entry in plan["finalists"].items():
        body = entry["body"]
        rotor = old.part(body)
        if uid != body["carbon_sha256"] or not n.a.START <= body["pair_mDa"] < n.a.LIMIT:
            raise ValueError("Unexpected carbon set or mass")
        drawings[uid] = dict(
            key="updated-240317",
            pair_mDa=body["pair_mDa"],
            atoms=len(rotor.atoms),
            slots=entry["slots"],
        )
    if not 2 <= len(drawings) <= 40 or not set(n.settings()["parents"].values()) <= drawings.keys():
        raise ValueError("Unexpected nominations")
    return drawings


def inputs(choices):
    plan = n.read(choices)
    cfg, _ = rig.inputs()
    solver = rig.header(old.old.LIBRARY)
    if r.read(r.LOADED)["solver"] != solver:
        raise ValueError("Different fixture")
    return (
        cfg,
        plan,
        dict(
            version="reinforce-static-1",
            choices=choices,
            search=plan["history"],
            solver=solver,
            program=n.digest(Path(__file__)),
            sources={
                q.__name__.split(".")[-1]: n.digest(Path(q.__file__))
                for q in (old, old.old, old.results, proof, base, base.state)
            },
            drawings=inventory(plan),
        ),
    )


def combine(cfg, header, trials):
    if list(header["drawings"]) != list(trials):
        raise ValueError("Incomplete or reordered candidate set")
    prior = r.read(r.LOADED)["trials"]
    assessments = {}
    for k, t in trials.items():
        if t["failure"] is not None and t["failure"] not in old.FAILURES:
            raise ValueError("Unknown failure")
        if k in prior and r.c.encode(t) != r.c.encode(prior[k]):
            raise ValueError("Earlier load trial did not reproduce")
        assessments[k] = old.results.assess(cfg, t)
    return dict(**header, trials=trials, judgments=assessments)


def measure(args, cfg, plan, header):
    if n.digest(args.library) != header["solver"]["library"]:
        raise ValueError("Different LAMMPS build")
    rig.accessible(args.root, args.verify, args.state_reserve_gb)
    drawings = header["drawings"]
    rig.f.budget(args.root, args.state_reserve_gb, len(drawings) * 5_000_000)
    calls = [(args, cfg, v["key"], plan["finalists"][uid]["body"]) for uid, v in drawings.items()]
    trials = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        for uid, q in zip(drawings, workers.map(old.worker, calls), strict=True):
            trials[uid] = q
            print("drawing", len(trials), "of", len(drawings), flush=True)
    return combine(cfg, header, trials)


def metadata(args, data, items):
    validation = proof.record(
        SimpleNamespace(choices=args.choices, replay=data["search"], loads=args.loads), data, items
    )
    return dict(version="reinforce-audit-1", script=n.digest(Path(__file__)), comparison=validation)


def audit(args, plan, data):
    if n.digest(args.library) != data["solver"]["library"]:
        raise ValueError("Changed LAMMPS library")
    root = args.root
    if (
        root.is_symlink()
        or not root.is_dir()
        or {p.name for p in root.iterdir()} != set(data["drawings"])
    ):
        raise ValueError("Wrong directory inventory")
    sim = rig.Simulator.local()
    items = {}
    for uid, v in data["drawings"].items():
        folder = root / uid
        rows = data["trials"][uid]["readings"]
        part = old.part(plan["finalists"][uid]["body"])
        obj = dict(atomic_numbers=part.atoms.numbers, positions_angstrom=part.atoms.xyz)
        files = [rig.state_file(folder, v["key"], i) for i in range(len(rows))]
        if folder.is_symlink() or not folder.is_dir() or set(folder.iterdir()) != set(files):
            raise ValueError("Different state inventory")
        first = prev = last = None
        frames = []
        for f, row in zip(files, rows, strict=True):
            if f.is_symlink() or not f.is_file() or f.stat().st_size != 48 * v["atoms"]:
                raise ValueError("Expected original forces and coordinates")
            array = base.state.array(v["atoms"], f.read_bytes(), row["state_sha256"])
            derived = base.state.compare(obj, row, array, first, prev)
            forces = base.check_endpoint(sim, args.library, part, row, array)
            energy = None if last is None else base.budget(last, row)
            frames.append(dict(index=row["index"], potential_drop_eV=energy, **derived, **forces))
            prev = array[:, :3]
            if first is None:
                first = prev
            last = row
        items[uid] = frames
        print("checked", len(items), "of", len(data["drawings"]), flush=True)
    return metadata(args, data, items)


def read(path, sha):
    if path.is_symlink() or n.digest(path) != sha:
        raise ValueError("Changed measurement or audit")
    return r.read(path)


def run(args):
    cfg, plan, header = inputs(args.choices)
    if args.phase == "measure":
        return measure(args, cfg, plan, header)
    data = read(n.LOADS, args.loads)
    if r.c.encode(combine(cfg, header, data["trials"])) != r.c.encode(data):
        raise ValueError("Different fixture or judgment")
    if args.phase == "audit":
        return audit(args, plan, data)
    checked = read(n.AUDIT, args.audit)
    if r.c.encode(checked) != r.c.encode(metadata(args, data, checked["comparison"]["drawings"])):
        raise ValueError("Different state comparison")
    return dict(
        version="reinforce-grades-1",
        specification=n.PIN,
        choices=args.choices,
        loads=args.loads,
        audit=args.audit,
        script=n.digest(Path(__file__)),
        **n.a.standings(plan, data["judgments"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"measure": n.LOADS, "audit": n.AUDIT, "grade": n.GRADE}
    parser.add_argument("phase", choices=paths)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--loads")
    parser.add_argument("--audit")
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--state-reserve-gb", type=float, default=10)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dest = paths[args.phase]
    if dest.is_symlink() or dest.exists() == args.record:
        parser.error("Expected a new file to record, or the saved result to verify")
    if bool(args.loads) != (args.phase != "measure") or bool(args.audit) != (args.phase == "grade"):
        parser.error("Supply --loads after measurement and --audit for grading only")
    rig.f.budget(dest.parent, args.reserve_gb, 6_000_000)
    data = run(args)
    rig.save(dest, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(dest, n.digest(dest))


if __name__ == "__main__":
    main()
