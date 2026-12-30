"""Replay four independently selected A-like repairs under three loads and both signs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import gear_states as atoms
from atompile import steady_patch as a
from atompile.fetch import digest

if __package__:
    from . import return_trials as r
else:
    import return_trials as r

CFG = Path("configs/steady-patch.json")
PROOF = Path("reports/rim-patch.json")
MAP = Path("reports/rim-patch-plan.json")
RAW = Path("reports/steady-patch.json.gz")
OUT = Path("reports/steady-patch.json")
s, op, rig = r.s, r.op, r.rig


def setup():
    if CFG.is_symlink() or digest(CFG) != a.PIN:
        raise ValueError("Wrong comparison")
    cfg = json.loads(CFG.read_bytes())
    pins = cfg["inputs"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in pins.items()):
        raise ValueError("Changed analysis or parent")
    vote = pins[str(r.players.PICKS)]
    data = r.inputs(vote)
    drawing, _, profiles, old = data
    first, initial = r.selection(vote, pins[str(r.FIRST)], data)
    prior = json.loads(PROOF.read_bytes())
    plan = json.loads(MAP.read_bytes())
    selected = a.select(cfg, first, prior)
    chosen = {r.g.name(drawing, i): profiles[r.g.name(drawing, i)] for i in selected}
    baseline = json.loads(s.OUT.read_bytes())
    return dict(
        spec=cfg,
        drawing=drawing,
        first=first,
        previous=prior,
        plan=plan,
        initial=initial,
        baseline=baseline,
        profiles=chosen,
        fields=old["fields"],
        limits=old["limits"],
    )


def subset(folder, label, core, sha):
    path = folder / label
    if path.resolve() != path or not path.is_file() or path.stat().st_size != 48 * r.g.SIZE:
        raise ValueError("Wrong atom state")
    state = atoms.array(r.g.SIZE, path.read_bytes(), sha)
    if len(core) != 29 or len(set(core)) != 29 or min(core) < 0 or max(core) >= len(state):
        raise ValueError("Different patch")
    return dict(state=sha, xyz=state[core, :3].tolist())


def parent(root, plan):
    folder = root / "service-loads" / r.g.LEVEL / "first" / a.task.PARENT
    ref = {
        key: subset(folder, label, plan["core"], plan[key])
        for key, label in [("zero", "zero.bin"), ("release", "04/-1265.off.bin")]
    }
    a.markers(plan, ref)
    return ref


def collect(root, output, plan, profiles):
    levels = s.collect(output, dict(torques=a.task.LEVELS, profiles=profiles), a.PIN)
    patches = {}
    for level, records in levels.items():
        patches[level] = {}
        for sha, row in records.items():
            folder = output / level / "first" / sha
            ids = plan["links"][sha]["core"]
            patches[level][sha] = {
                tag: subset(folder, label, ids, item["state_sha256"])
                for tag, label, item in a.entries(row)
                if item is not None
            }
    return dict(records=levels, patches=patches, parent=parent(root, plan))


def report(data, table):
    return dict(
        version="steady-patch-1",
        protocol=a.PIN,
        records=digest(RAW),
        runner=digest(Path(__file__)),
        analysis=digest(Path(a.__file__)),
        **a.grade(**data, archive=table),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pilot", "measure", "repeat", "record", "verify", "check"))
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 4), default=1)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--level", choices=s.a.LEVELS)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    measuring = args.mode in ("measure", "repeat")
    if measuring != bool(args.level) or (not args.root and args.mode != "check"):
        p.error("Give the root of the existing Service Loads run and a level only for measuring")
    data = setup()
    if args.mode != "check":
        root = args.root.absolute()
        rig.accessible(root, True, args.reserve_gb)
        args.root = root / "steady-patch"
        if args.mode == "pilot":
            ref = parent(root, data["plan"])
            for i in a.MOVES:
                r.geometry(data["drawing"], i, data["fields"])
            print(a.PIN, sorted(ref), len(data["profiles"]), flush=True)
            return
    if measuring:
        args.plan, args.start, args.end = a.PIN, 0, None
        r.sweep(args, data["drawing"], data["profiles"], data, list(a.MOVES))
        return
    record = args.mode == "record"
    if record:
        if OUT.is_symlink() or OUT.exists() or RAW.is_symlink() or RAW.exists():
            raise ValueError("Record to fresh paths only")
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    measured = (
        None if args.mode == "check" else collect(root, args.root, data["plan"], data["profiles"])
    )
    archive = op.archive(RAW, measured, record)
    result = report(data, archive)
    op.write_once(OUT, r.encode(result), not record)
    print(digest(OUT), result["steady"], result["full"], flush=True)


if __name__ == "__main__":
    main()
