"""Carry the exact released atom order and forces into each new signed push."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import free_states
from atompile import load_sequences as g
from atompile import shared_states as ss
from atompile.fetch import digest
from atompile.rim_signals import compare
from nanollm.workshop import return_exchange as edits

if __package__:
    from . import prepared_gears as pg
else:
    import prepared_gears as pg

s, p, op, rig, encode = pg.s, pg.p, pg.op, pg.rig, pg.encode
CFG = Path("configs/load-sequences.json")
ROOT = Path("runs/load-sequences")
OUT = Path("reports/load-sequences.json")
RAW = Path("reports/load-sequences.json.gz")
REPAIR = Path("reports/return-exchange.json")
RECORDS = Path("reports/return-exchange.json.gz")
PASSES = ("measure", "repeat")


def inputs():
    plan = op.cycles.s.validate(CFG, g.RULES)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in plan["sources"].items()):
        raise ValueError("Changed configuration or source code")
    prep, _, old, new, before, starts = pg.inputs()
    drawing = edits.frozen(plan["sources"][str(edits.PLAN)])
    picks = json.loads(edits.PICKS.read_bytes())
    g.validate(plan, prep, drawing, picks)
    service = json.loads(s.PLAN.read_bytes())
    child = drawing["children"][plan["edit"]]
    profiles = {
        **service["profiles"],
        child["carbon_sha256"]: g.repairs.profile(child, service["calibration"]),
    }
    return plan, profiles, old, new, drawing, before, starts


def bodies(data):
    plan, profiles, old, new, drawing, _, _ = data
    candidates = s.parts(old, new)
    k, built = edits.rotor(drawing["row"], plan["edit"], drawing["deleted"])
    if k in candidates or k != plan["gears"]["edited"] or op.fixtures({k: built}) != old["fields"]:
        raise ValueError("Wrong edited design")
    candidates[k] = built
    items = {k: candidates[k] for k in plan["gears"].values()}
    if any(len(v.atoms) != profiles[k]["follower_atoms"] for k, v in items.items()):
        raise ValueError("Unexpected site count")
    return items


def safe(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Missing path or link")
    result = set()
    for q in folder.iterdir():
        if q.is_symlink() or not q.is_file():
            raise ValueError("Unexpected output in step")
        result.add(q.name)
    return result


def read(folder):
    path = folder / "record.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 125000:
        raise ValueError("Missing step record")
    data = path.read_bytes()
    result = json.loads(data)
    if data != encode(result):
        raise ValueError("Changed record encoding")
    return result


def ensure(folder, emit):
    if folder.is_symlink():
        raise ValueError("Unexpected output link")
    if not folder.exists():
        if emit is None:
            raise FileNotFoundError("Missing measurement")
        with TemporaryDirectory(dir=folder.parent, prefix="running-") as tmp:
            work = Path(tmp)
            doc = emit(work)
            rig.save(work / "record.json", encode(doc))
            work.rename(folder)
    return read(folder)


def init(args, phase, gear, role, name, source, engine, first, metric, work):
    if role == "prepared":
        start = args.starts / "high" / ("first" if phase == "measure" else "second") / name / "04"
        if any(x.is_symlink() for x in (start, *list(start.parents)[:4])):
            raise ValueError("Unexpected initial state path")
        zero, values = pg.initial(start, gear, source, engine, args.library)
        rig.save(work / "zero.bin", values.astype("<f8", copy=False).tobytes())
        return zero
    zero, _ = op.early.solve(engine, args.library, gear, first, metric, None, 0, work, "zero", 0)
    return zero


def action(args, engine, first, metric, gear, previous, level, axis, work):
    n = g.torque(level, axis)
    shares = g.s.op.layout(axis[:2])
    frame = s.ServiceFixture(**vars(op.cycles.frame(gear, shares)), magnitude=abs(n))
    if any(
        not np.array_equal(getattr(frame, k), getattr(first, k))
        for k in ("hub", "x", "z", "bonds", "order")
    ):
        raise ValueError("Different sites, support or bonds")
    return s.push(engine, args.library, gear, frame, metric, shares, work, n, previous)


def initial(folder, gear, zero, limits):
    expected = {"record.json"}
    data = None
    z, x = gear.atoms.numbers, gear.atoms.xyz
    status = g.s.arc.point(zero, 0, limits)
    if zero["record"] is not None:
        expected.add("zero.bin")
        data = p.positions(folder, "zero.bin", zero["record"], len(z))
        proof = free_states.compare(z, x, 0, zero["record"], data, data[:, :3])
        compare(zero["audit"], proof)
    if safe(folder) != expected:
        raise ValueError("Unexpected initial files")
    return (zero["record"], data) if status == "resolved" else None


def certify(folder, gear, previous, level, axis, pulse, profile, old):
    z, x = gear.atoms.numbers, gear.atoms.xyz
    shares = g.s.op.layout(axis[:2])
    name = str(g.torque(level, axis))
    expected = {"record.json"}
    base, source = previous
    _, proceed = g.progress(base, pulse, level, axis, profile, old)
    final = None
    if pulse["record"] is not None:
        expected.add(name + ".bin")
        entry = pulse["record"]
        under = p.positions(folder, name + ".bin", entry, len(z))
        compare(pulse["audit"], g.s.check(z, x, shares, source, under, entry))
        release = pulse["release"]
        if release["record"] is not None:
            expected.add(name + ".off.bin")
            endpoint = release["record"]
            final = p.positions(folder, name + ".off.bin", endpoint, len(z))
            checks = ss.check(z, x, shares, under[:, :3], final, endpoint)
            proof = ss.off(z, source, under, final, base, entry, endpoint, checks, shares, x)
            compare(release["audit"], proof)
    if safe(folder) != expected:
        raise ValueError("Wrong step files")
    new = g.p.prior.center(pulse["release"], old["limits"]) if proceed else None
    return new, final


def traverse(args, data, items, phase, role, mode, create):
    plan, profiles, old, _, _, _, starts = data
    name = plan["gears"][role]
    gear = items[name]
    profile = profiles[name]
    home = args.root / role / phase / mode
    rig.accessible(home, not create, args.reserve_gb)
    if create:
        rig.f.budget(home, args.reserve_gb, 33_000_000)
    engine = rig.Simulator.local() if create else None
    first = p.model.Fixture.build(gear, 0)
    metric = p.scale.metric(first)

    def start(work):
        return init(args, phase, gear, role, name, starts.get(name), engine, first, metric, work)

    zero = ensure(home / "start", start if create else None)
    reference = initial(home / "start", gear, zero, old["limits"])
    if role == "prepared" and zero["record"] != starts[name]:
        raise ValueError("Changed original preparation")
    steps = []
    previous = reference
    expected = {"start"}
    for i, (level, axis) in enumerate(g.schedule(mode)):
        if previous is None:
            break
        folder = home / f"cycle-{i + 1:02d}"
        expected.add(folder.name)

        def build(work, prev=previous, key=level, tag=axis):
            return action(args, engine, first, metric, gear, prev, key, tag, work)

        pulse = ensure(folder, build if create else None)
        ref, values = certify(folder, gear, previous, level, axis, pulse, profile, old)
        drift = None if values is None else g.movement(gear.atoms.numbers, reference[1], values)
        step = {
            "from": previous[0]["state_sha256"],
            "level": level,
            "axis": axis,
            "pulse": pulse,
            "drift": drift,
        }
        _, other = g.classify(reference[0], previous[0], step, level, axis, profile, old)
        if ref != other:
            raise ValueError("Changed reference")
        steps.append(step)
        previous = (ref, values) if ref is not None else None
        if create:
            print(phase, role, mode, i + 1, "cycles", flush=True)
    if {v.name for v in home.iterdir()} != expected:
        raise ValueError("Unexpected pulse folders")
    return dict(role=role, mode=mode, rules=g.RULES, gear=name, zero=zero, steps=steps)


def source():
    return dict(
        rules=g.RULES,
        runner=digest(Path(__file__)),
        score=digest(Path(g.__file__)),
        library=p.original.LIBRARY,
    )


def execute(args, data):
    measuring = args.stage in PASSES
    if measuring and digest(args.library) != p.original.LIBRARY:
        raise ValueError("Need the pinned solver")
    items = bodies(data)
    rig.accessible(args.root, not measuring, args.reserve_gb)
    result = {}
    if not measuring and {x.name for x in args.root.iterdir()} != set(g.ROLES):
        raise ValueError("Incomplete inventory")
    for role in [args.role] if measuring else g.ROLES:
        result[role] = {}
        root = args.root / role
        rig.accessible(root, not measuring, args.reserve_gb)
        tag = root / "source.json"
        op.write_once(
            tag, encode(source()), not measuring or args.stage == "repeat" or tag.exists()
        )
        for phase in PASSES:
            building = measuring and args.stage == phase
            target = root / phase
            rig.accessible(target, not building, args.reserve_gb)
            for mode in op.ranges(g.MODES, phase == "repeat"):
                row = traverse(args, data, items, phase, role, mode, building)
                if result[role].setdefault(mode, row) != row:
                    raise ValueError("Different path on repeat")
            if {x.name for x in target.iterdir()} != set(g.MODES):
                raise ValueError("Wrong path inventory")
            if building:
                break
    return result


def baselines(data, prep_pin, edited_pin):
    if not prep_pin or not edited_pin or digest(pg.OUT) != prep_pin or digest(REPAIR) != edited_pin:
        raise ValueError("Need both independent service panels")
    plan, profiles, old, _, _, before, starts = data
    config = json.loads(pg.SPEC.read_bytes())
    normal = op.archive(s.RAW, None, False)
    prepared = op.archive(pg.RAW, None, False)
    original = pg.report(config, dict(profiles=profiles), old, before, starts, prepared)
    op.write_once(pg.OUT, encode(original), True)
    edited = op.archive(RECORDS, None, False)
    known = json.loads(REPAIR.read_bytes())
    key = plan["gears"]["edited"]
    choice = known["bodies"][str(plan["edit"])]
    if (
        known["raw"] != digest(RECORDS)
        or choice["carbon_sha256"] != key
        or known["inventory"] != plan["sources"][str(edits.PLAN)]
        or known["players"] != plan["sources"][str(edits.PICKS)]
    ):
        raise ValueError("Different reference repair")
    levels = {
        k: g.s.evaluate(edited[k][key], n, profiles[key], old["fields"], old["limits"])
        for k, n in g.p.TORQUES.items()
    }
    if levels != choice["levels"]:
        raise ValueError("Incorrect independent repair result")
    results = {}
    for role, name in plan["gears"].items():
        if role == "prepared":
            rows, decision = prepared, original["results"]["primary"]
        elif role == "edited":
            rows, decision = edited, choice
        else:
            rows, decision = normal, before["bodies"][name]
        results[role] = rows, g.p.cycles(decision)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*PASSES, "inventory", "record", "verify", "check"))
    cli.add_argument("--role", choices=g.ROLES)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--starts", type=Path, default=s.ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--prepared")
    cli.add_argument("--edited")
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    a = cli.parse_args()
    decision = a.stage in ("record", "verify", "check")
    if (
        (a.stage in PASSES) != bool(a.role)
        or bool(a.prepared) != decision
        or bool(a.edited) != decision
        or a.starts.resolve() == a.root.resolve()
    ):
        cli.error("Select the drawing for measurement and lock earlier results before scoring")
    data = inputs()
    if a.stage == "inventory":
        print(source(), len(bodies(data)), flush=True)
        return
    if not decision:
        execute(a, data)
        return
    reference = baselines(data, a.prepared, a.edited)
    recording = a.stage == "record"
    if recording:
        if any(path.is_symlink() or path.exists() for path in (RAW, OUT)):
            raise FileExistsError("Fresh reports only")
        rig.f.budget(OUT.parent, a.output_reserve_gb, 2 * op.LIMIT)
    results = None if a.stage == "check" else execute(a, data)
    ledger = op.archive(RAW, results, recording)
    doc = g.report(data[0], ledger, data[1], data[2], reference)
    published = dict(
        version="sequences-1",
        **source(),
        prepared=a.prepared,
        edited=a.edited,
        raw=digest(RAW),
        **doc,
    )
    op.write_once(OUT, encode(published), not recording)
    print(digest(OUT), doc["requests"], doc["passed"], flush=True)


if __name__ == "__main__":
    main()
