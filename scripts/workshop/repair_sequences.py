"""Apply both earlier 24-cycle paths to the four qualifying equal-mass repairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import repair_sequences as g
from atompile.fetch import digest

if __package__:
    from . import load_sequences as s
    from . import steady_patch as a
else:
    import load_sequences as s
    import steady_patch as a

op, rig, encode = s.op, s.rig, s.encode
CFG = Path("configs/repair-sequences.json")
ROOT = Path("runs/repair-sequences")
OUT = Path("reports/repair-sequences.json")
RAW = Path("reports/repair-sequences.json.gz")


def setup():
    if CFG.is_symlink() or digest(CFG) != g.RULES:
        raise ValueError("Changed protocol")
    cfg = json.loads(CFG.read_bytes())
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items()):
        raise ValueError("Changed baseline")
    data = a.setup()
    initial = op.archive(a.RAW, None, False)
    prior = a.report(data, initial)
    op.write_once(a.OUT, encode(prior), True)
    g.validate(cfg, prior)
    s.inputs()
    old = dict(fields=data["fields"], limits=data["limits"])
    parts = {}
    for role, key in cfg["gears"].items():
        k = int(role.split("-")[1])
        row = data["drawing"]
        target, part = s.edits.rotor(row["row"], k, row["deleted"])
        if (
            key != target
            or op.fixtures({key: part}) != old["fields"]
            or len(part.atoms) != data["profiles"][key]["follower_atoms"]
        ):
            raise ValueError("Changed repaired structure")
        parts[key] = part
    state = cfg, data["profiles"], old, None, None, None, {}
    return state, parts, initial, prior, data["plan"]


def meta():
    return dict(
        version="repair-sequences-1",
        protocol=g.RULES,
        runner=digest(Path(__file__)),
        score=digest(Path(g.__file__)),
        base=s.source(),
    )


def extract(root, trial, plan):
    core = plan["links"][trial["gear"]]["core"]
    result = {}
    for k, label, rec in g.points(trial):
        if rec is None:
            continue
        path = "start/" + label if k == "start" else label
        result[k] = a.subset(root, path, core, rec["state_sha256"])
    return dict(trial=trial, patches=result)


def execute(args, data, items, mapping):
    measuring = args.stage in s.PASSES
    if measuring and digest(args.library) != s.p.original.LIBRARY:
        raise ValueError("Need the pinned solver")
    rig.accessible(args.root, not measuring, args.reserve_gb)
    result = {}
    if not measuring and {x.name for x in args.root.iterdir()} != set(g.ROLES):
        raise ValueError("Incomplete inventory")
    for role in [args.role] if measuring else g.ROLES:
        result[role] = {}
        root = args.root / role
        rig.accessible(root, not measuring, args.reserve_gb)
        tag = root / "source.json"
        op.write_once(tag, encode(meta()), not measuring or args.stage == "repeat" or tag.exists())
        for phase in s.PASSES:
            building = measuring and args.stage == phase
            target = root / phase
            rig.accessible(target, not building, args.reserve_gb)
            for mode in op.ranges(g.seq.MODES, phase == "repeat"):
                trial = s.traverse(args, data, items, phase, role, mode, building)
                row = extract(target / mode, trial, mapping)
                if result[role].setdefault(mode, row) != row:
                    raise ValueError("Different path on repeat")
            if {x.name for x in target.iterdir()} != set(g.seq.MODES):
                raise ValueError("Wrong path inventory")
            if building:
                break
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("inventory", *s.PASSES, "record", "verify", "check"))
    p.add_argument("--role", choices=g.ROLES)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    if bool(args.role) != (args.stage in s.PASSES):
        p.error("Only measurement accepts a role")
    args.root = args.root.absolute()
    data, items, initial, prior, plan = setup()
    if args.stage == "inventory":
        print(meta(), len(items), flush=True)
        return
    if args.stage in s.PASSES:
        execute(args, data, items, plan)
        return
    recording = args.stage == "record"
    if recording:
        if any(q.exists() or q.is_symlink() for q in (OUT, RAW)):
            p.error("Fresh reports only")
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    raw = None if args.stage == "check" else execute(args, data, items, plan)
    ledger = op.archive(RAW, raw, recording)
    doc = g.report(data[0], prior, ledger, data[1], data[2], initial, plan)
    op.write_once(OUT, encode(dict(**meta(), raw=digest(RAW), **doc)), not recording)
    print(digest(OUT), doc["full"], doc["stable"], flush=True)


if __name__ == "__main__":
    main()
