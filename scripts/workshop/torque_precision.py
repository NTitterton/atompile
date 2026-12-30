"""Repeat the near-boundary deflection readings with tighter force targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import torque_precision as check
from atompile.fetch import digest

if __package__:
    from . import rim_thresholds as rt
else:
    import rim_thresholds as rt

op, p, rig, m = rt.op, rt.p, rt.rig, rt.p.model
CFG = Path("configs/torque-precision.json")
PIN = "ac1ce42f4b5d25f6648a105b9b40b753d7c5f4de37cbc7f87b6b35d24805b9eb"
OUT = Path("reports/torque-precision.json")
RAW = Path("reports/torque-precision.json.gz")
ROOT = Path("runs/torque-precision")


def inputs():
    rules = rt.cycles.s.validate(CFG, PIN)
    if (
        rules["body"] != check.NAME
        or tuple(rules["signed"]) != check.LOADS
        or tuple(rules["restart"]) != check.RESTART
        or rules["limit"] != 512
        or rules["targets_eV_A"] != [check.TARGETS[k] for k in ("tight", "final")]
        or check.TARGETS["fresh"] != check.TARGETS["final"]
        or any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in rules["evidence"].items())
    ):
        raise ValueError("Changed inputs")
    plan, fit, limits = rt.fixed()
    prior = op.archive(rt.RAW, None, False)
    if rt.encode(rt.report(plan, fit, limits, prior)) != rt.OUT.read_bytes():
        raise ValueError("Different original result")
    shares = check.trial.allocations(plan, fit)[check.NAME]["shares"]
    if prior[check.NAME]["shares"] != shares:
        raise ValueError("Changed allocation")
    return prior, shares, limits


def solve(sim, library, frame, metric, start, n, target, fresh):
    with rig.initial.check_state(sim, library, frame.z, start, frame.hub) as engine:
        if engine.version != rig.VERSION:
            raise ValueError("Changed version")
        if fresh:
            y, e, f, info = m.relax(engine.compute, frame, metric, start, n, target=target)
        else:
            force = m.applied(engine.compute, start, frame.external(n))
            y, _, trace = m.refine(force, frame, metric, start, target=target, limit=512)
            e, f = engine.compute(y)
            info = dict(refine=trace)
    with rig.initial.check_state(sim, library, frame.z, y, frame.hub) as engine:
        if engine.version != rig.VERSION:
            raise ValueError("Wrong verification build")
        energy, internal = engine.compute(y)
    return (
        y,
        energy,
        internal,
        dict(
            solver=info,
            fresh_eV=abs(e - energy),
            fresh_force_eV_A=float(np.max(np.abs(f - internal))),
        ),
    )


def evaluate(params, folder, key, n, before, zero):
    part, shares, frame, metric, sim, library = params
    which = key.split(".")[0]
    if before is None or (n and zero is None):
        return op.early.stopped("missing prerequisite"), None
    start = before[frame.order, :3]
    try:
        y, e, f, info = solve(
            sim, library, frame, metric, start, n, check.TARGETS[which], which == "fresh"
        )
    except ValueError as error:
        if str(error) not in op.early.sim.lab.FAILURES:
            raise
        return op.early.stopped(str(error)), None
    ref = zero[frame.order, :3] if n else y
    payload = rig.state_bytes(frame.order, y, f)
    file = key + ".bin"
    rec = dict(
        **m.diagnostics(frame, ref, y, e, f, n),
        **info,
        contacts=rig.initial.contacts(frame.z, y, frame.bonds),
        state_sha256=hashlib.sha256(payload).hexdigest(),
    )
    rig.save(folder / file, payload)
    state = p.positions(folder, file, rec, len(frame.z))
    z, x = part.atoms.numbers, part.atoms.xyz
    if n:
        audit = rt.api.check(z, x, shares, zero, state, rec)
    else:
        audit = rt.cycles.grade.check(z, x, shares, state[:, :3], state, rec)
    audit.update(p.inspect(sim, library, part, rec, state))
    return dict(failure=None, record=rec, audit=audit), state


def measure(args, prior, shares, limits):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed engine")
    reverse = args.mode == "repeat"
    stage = "second" if reverse else "first"
    rig.accessible(args.root, False, args.reserve_gb)
    folder = args.root / stage
    rig.accessible(folder, False, args.reserve_gb)
    op.write_once(args.root / "rules.sha256", PIN.encode(), reverse)
    original, parts = op.early.plan()
    if rt.encode(original) != op.early.PLAN.read_bytes():
        raise ValueError("Different drawing")
    part = parts[check.NAME]
    frame = rt.cycles.frame(part, shares)
    sim = rig.Simulator.local()
    params = part, shares, frame, p.scale.metric(frame), sim, args.library
    existing = check.earlier(prior)
    points, states = {}, {}
    for label, row in existing.items():
        n = int(label.split(".")[1])
        parent = args.inputs if n else args.starts
        base = parent / stage / check.NAME
        if parent.is_symlink() or (parent / stage).is_symlink() or base.is_symlink():
            raise ValueError("Unsafe endpoint path")
        state = p.positions(base, str(n) + ".bin" if n else "zero.bin", row["record"], len(frame.z))
        p.inspect(sim, args.library, part, row["record"], state)
        states[label] = state
    for group, all_loads in check.schedule().items():
        sequence = ([0] if 0 in all_loads else []) + list(
            op.ranges([x for x in all_loads if x], reverse)
        )
        zero = ("final" if group == "fresh" else group) + ".0"
        for n in sequence:
            key = group + "." + str(n)
            source = check.parent(group, n)
            row, state = evaluate(
                params, folder, key, n, states[source], states[zero] if n else None
            )
            row["source"] = (
                existing[source]["record"]["state_sha256"] if states[source] is not None else None
            )
            row["zero"] = (
                points[zero]["record"]["state_sha256"] if n and states[zero] is not None else None
            )
            existing[key] = points[key] = row
            states[key] = state
            print(stage, key, check.resolved(row, n, check.TARGETS[group], limits), flush=True)
    check.reduce_points(points, prior, limits)
    rig.save(folder / "points.json", rt.encode(points))
    if reverse:
        if (args.root / "first").is_symlink() or (args.root / "first" / "points.json").is_symlink():
            raise ValueError("Invalid first run")
        op.write_once(args.root / "first" / "points.json", rt.encode(points), True)


def collect(root):
    if root.is_symlink() or {x.name for x in root.iterdir()} != {"rules.sha256", "first", "second"}:
        raise ValueError("Invalid working folder")
    op.write_once(root / "rules.sha256", PIN.encode(), True)
    pairs = []
    for stage in ("first", "second"):
        folder = root / stage
        src = folder / "points.json"
        if folder.is_symlink() or src.is_symlink() or src.stat().st_size > op.LIMIT:
            raise ValueError("Unexpected endpoint folder")
        rows = json.loads(src.read_bytes())
        if src.read_bytes() != rt.encode(rows) or set(rows) != {
            k + "." + str(n) for k, seq in check.schedule().items() for n in seq
        }:
            raise ValueError("Changed row set")
        expected = {"points.json"}
        for k, row in rows.items():
            if row["record"] is not None:
                path = folder / (k + ".bin")
                if path.is_symlink() or digest(path) != row["record"]["state_sha256"]:
                    raise ValueError("Changed force or position")
                expected.add(path.name)
        if {x.name for x in folder.iterdir()} != expected:
            raise ValueError("Unexpected output")
        pairs.append(rows)
    if rt.encode(pairs[0]) != rt.encode(pairs[1]):
        raise ValueError("Different independent calculations")
    return pairs[0]


def report(data, prior, limits):
    return dict(
        version="torque-precision-1",
        rules=PIN,
        script=digest(Path(__file__)),
        scoring=digest(Path(check.__file__)),
        raw=digest(RAW),
        **check.reduce_points(data, prior, limits),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("measure", "repeat", "pack", "check"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--inputs", type=Path, default=rt.ROOT)
    cli.add_argument("--starts", type=Path, default=op.early.ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--record", action="store_true")
    flags.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if (args.mode == "pack") != (args.record or args.verify):
        cli.error("Use --record or --verify when packing")
    prior, shares, limits = inputs()
    if args.mode in ("measure", "repeat"):
        measure(args, prior, shares, limits)
        return
    if args.record:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
        if OUT.exists() or OUT.is_symlink():
            raise ValueError("Require a fresh report")
    fresh = collect(args.root) if args.mode == "pack" else None
    rows = op.archive(RAW, fresh, args.record)
    op.write_once(OUT, rt.encode(report(rows, prior, limits)), not args.record)
    print(digest(OUT))


if __name__ == "__main__":
    main()
