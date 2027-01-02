"""Check all remaining exchanges inside the Two Atoms mass budget."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from atompile import remaining_exchanges as study
from atompile.fetch import digest

if __package__:
    from . import refill_loads as prior
else:
    import refill_loads as prior

trial, op, rig = prior.trial, prior.op, prior.rig
encode = study.encode
PLAN, OUT, RAW = study.PLAN, study.RESULT, study.RAW


def identity(plan, previous, pin):
    known = prior.identity(previous)
    if any(encode(previous[k]) != encode(v) for k, v in known.items()):
        raise ValueError("Earlier code, simulator or selection changed")
    return dict(
        version="remaining-exchanges-1",
        protocol=study.PIN,
        plan=pin,
        runner=digest(Path(__file__)),
        analyst=digest(Path(study.__file__)),
        previous=plan["previous"],
        inputs=known,
    )


def geometry(plan, previous):
    jobs = {n: plan["jobs"][n] for n in plan["measure"]}
    info, gears = prior.geometry(dict(jobs=jobs, source=plan["solver"]))
    for key in study.CONTROLS:
        if encode(info["drawings"][key]) != encode(previous["drawings"][key]):
            raise ValueError("Control has changed")
    if len(gears) != 208 or set(gears) != set(jobs):
        raise ValueError("Wrong trial size")
    return info, gears


def evaluate(plan, previous, old, info, raw, pin):
    if set(raw) != set(plan["measure"]) or set(info["jobs"]) != set(raw):
        raise ValueError("Incomplete signed trials")
    results = {}
    visits = states = 0
    tor = study.s.e.cut.TORQUE
    for name, x in raw.items():
        if (
            x["plan"] != pin
            or x["name"] != name
            or x["level"] != trial.old.LEVEL
            or x["magnitude"] != tor
            or encode(info["jobs"][name]) != encode(plan["jobs"][name])
        ):
            raise ValueError("Wrong signed trial")
        profile = info["profiles"][name]
        detail = trial.a.evaluate(x, tor, profile, info["fields"], info["limits"])
        results[name] = dict(**detail, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])
        starts = trial.static.states(x)
        visits += len(starts)
        states += sum(t["record"] is not None for t in starts.values())
    if visits != plan["states"]:
        raise ValueError("Missing trial states")
    decision = study.compare(plan, previous, old, raw, info["drawings"], results)
    return dict(
        states=states,
        repeated=states,
        visits=visits,
        missing=visits - states,
        controls=list(study.CONTROLS),
        drawings=info["drawings"],
        nominal_pN_nm=tor,
        results=results,
        decision=decision,
    )


def archive(path, rows, create):
    """Compare both orders before publishing. Resume only with an identical archive."""
    if path.is_symlink():
        raise ValueError("Untrusted result path")
    if create and not path.exists():
        if not rows:
            raise ValueError("Expected measurements")
        buf = encode(rows)
        if len(buf) > study.LIMIT:
            raise ValueError("Too many observations")
        op.write_once(path, gzip.compress(buf, mtime=0), False)
    if not path.is_file() or path.stat().st_size > study.LIMIT:
        raise ValueError("Missing or oversized archive")
    with gzip.open(path, "rb") as f:
        buf = f.read(study.LIMIT + 1)
    if (
        len(buf) > study.LIMIT
        or encode(saved := json.loads(buf)) != buf
        or (rows is not None and encode(rows) != buf)
    ):
        raise ValueError("Different observations")
    return saved


def record(args, plan, previous, old, info):
    create = args.mode == "record"
    if OUT.is_symlink() or create and OUT.exists():
        raise ValueError("Use a fresh report")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * study.LIMIT)
    rows = None if args.mode == "check" else trial.collect(args, info["jobs"])
    raw = archive(RAW, rows, create)
    doc = dict(
        **args.source, raw=digest(RAW), **evaluate(plan, previous, old, info, raw, args.plan)
    )
    op.write_once(OUT, encode(doc), not create)
    result = doc["decision"]
    print(
        digest(OUT),
        doc["states"],
        result["new"]["complete"],
        result["selected"],
        result["order"][:2],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("plan", "confirm", "inputs", *trial.PHASES, "record", "verify", "check")
    )
    parser.add_argument("--previous", required=True)
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path, default=Path("runs/remaining-exchanges"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    if (args.mode in ("plan", "confirm")) != (args.plan is None):
        parser.error("Use --plan only after the population is registered")
    plan, previous, old = study.prepare()
    if args.previous != plan["previous"]:
        parser.error("Use the published static result as --previous")
    if args.mode in ("plan", "confirm"):
        if args.mode == "plan":
            rig.f.budget(PLAN.parent, args.output_reserve_gb, study.SIZE)
        op.write_once(PLAN, encode(plan), args.mode == "confirm")
        print(digest(PLAN), len(plan["new"]), plan["controls"], plan["states"])
        return
    study.checked(plan, args.plan)
    args.source = identity(plan, previous, args.plan)
    args.level = trial.old.LEVEL
    info, gears = geometry(plan, previous)
    if args.mode == "inputs":
        print(study.stamp(args.source), len(gears), sorted({len(g.atoms) for g in gears.values()}))
    elif args.mode in trial.PHASES:
        args.library = prior.run.engine(args.library, prior.e.r.config())
        rig.accessible(args.root, False, args.reserve_gb)
        if args.mode == "measure" and (args.root / "repeat").exists():
            raise ValueError("Repeat already started")
        trial.sweep(args, info, gears)
    else:
        record(args, plan, previous, old, info)


if __name__ == "__main__":
    main()
