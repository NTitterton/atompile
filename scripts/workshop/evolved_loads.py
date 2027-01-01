"""Reconstruct and measure distinct evolved finalists using the Four Cuts service fixture."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import evolved_loads as grade
from atompile.fetch import digest
from nanollm.workshop import evolving_paths as generate

if __package__:
    from . import restore_loads as run
else:
    import restore_loads as run

e, players = grade.e, grade.vote
trial, old = run.trial, generate.old
op, rig, encode = run.op, run.rig, run.encode
OUT = e.RESULT
RAW = OUT.with_suffix(".json.gz")


def identity(plan, picks, vote):
    modules = (
        run,
        trial,
        trial.a,
        trial.static,
        op,
        trial.p,
        rig,
        trial.score,
        trial.old,
        grade,
        grade.labels,
        players,
        e,
    )
    return dict(
        version="evolving-paths-1",
        protocol=e.PIN,
        questions=plan,
        choices=picks,
        search=vote["sources"]["search"],
        library=trial.p.original.LIBRARY,
        runner=digest(Path(__file__)),
        code={
            m.__name__.removeprefix("scripts.workshop."): digest(Path(m.__file__)) for m in modules
        },
        solver=generate.source(),
        reader=players.source(),
    )


def geometry(vote):
    _, jobs = grade.allocations(vote)
    doc, finalists = e.locked(vote["sources"]["search"])
    stock = e.stock()
    if doc["code"] != generate.source():
        raise ValueError("Require the registered solver")
    ref = old.start()[0]
    driver, body = old.p.c.stock()
    original = body.build(ref["removed"]).part
    settings = trial.settings()
    surface = trial.old.plan.service.exterior(original)
    drawings, gears, profiles = {}, {}, {}
    for name, job in jobs.items():
        carbon = job["carbon_sha256"]
        ids = finalists[carbon]
        variant = body.build(ids)
        mesh = old.f.parts.Mesh(driver, variant.part)
        desc = old.f.describe(old.f.Rig(name, mesh))
        if (
            not job["novel"]
            or stock.witness(ids) != job["novel"]
            or carbon != e.cut.edge.stamp(ids)
            or old.p.composition(variant.part) != stock.counts
            or desc["mass_mDa"] != e.MASS
            or any(
                desc[k] != ref[k] for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
            or not np.array_equal(trial.old.plan.service.exterior(variant.part), surface)
            or len(variant.caps) != job["caps"]
            or variant.checks["center_change_angstrom"] != job["center_change_A"]
            or old.stiffness(variant.part) != job["k_A2"]
        ):
            raise ValueError("Different composition, exposure, exterior or stiffness")
        drawings[name] = dict(
            **desc,
            removed=ids,
            carbon_sha256=carbon,
            novel=job["novel"],
            caps=job["caps"],
            center_change_A=job["center_change_A"],
        )
        profiles[name] = dict(
            mass_mDa=e.MASS,
            follower_atoms=desc["follower_atoms"],
            fallback=False,
            estimates=trial.score.estimates(stock.features, job),
        )
        gears[name] = variant.part
    if encode(op.fixtures(gears)) != encode(settings["fields"]) or len(
        {x["follower"] for x in drawings.values()}
    ) != len(gears):
        raise ValueError("Different force boundary or duplicate geometry")
    return dict(
        jobs=jobs,
        drawings=drawings,
        profiles=profiles,
        fields=settings["fields"],
        limits=settings["limits"],
    ), gears


def evaluate(picks, info, raw, pin):
    if set(raw) != set(info["jobs"]) or info["jobs"] != picks["jobs"]:
        raise ValueError("Different force panel")
    results = {}
    states = 0
    for k, row in raw.items():
        if row["name"] != k or row["plan"] != pin or row["level"] != trial.old.LEVEL:
            raise ValueError("Reassigned force trial")
        profile = info["profiles"][k]
        detail = trial.a.evaluate(row, e.cut.TORQUE, profile, info["fields"], info["limits"])
        results[k] = dict(**detail, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])
        states += sum(x["record"] is not None for x in trial.static.states(row).values())
    decision = grade.grade(picks, info["drawings"], results)
    return dict(
        drawings=info["drawings"],
        states=states,
        repeated=states,
        jobs=info["jobs"],
        nominal_pN_nm=e.cut.TORQUE,
        results=results,
        decision=decision,
    )


def record(args, picks, info):
    create = args.mode == "record"
    if any(path.is_symlink() or create and path.exists() for path in (OUT, RAW)):
        raise ValueError("Use fresh report paths")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    rows = None if args.mode == "check" else trial.collect(args, info["jobs"])
    data = op.archive(RAW, rows, create)
    doc = dict(**args.source, raw=digest(RAW), **evaluate(picks, info, data, args.plan))
    op.write_once(OUT, encode(doc), not create)
    print(digest(OUT), doc["states"], doc["decision"]["distinct"], doc["decision"]["primary"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", *trial.PHASES, "record", "verify", "check"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/evolving-loads"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    args.plan = args.choices
    args.level = trial.old.LEVEL
    _, vote = players.locked(args.questions, args.choices)
    info, gears = geometry(vote)
    args.source = identity(args.questions, args.choices, vote)
    if args.mode == "inputs":
        print(e.stamp(args.source), len(gears), {len(g.atoms) for g in gears.values()})
    elif args.mode in trial.PHASES:
        args.library = run.engine(args.library, e.r.config())
        rig.accessible(args.root, False, args.reserve_gb)
        if args.mode == "measure" and (args.root / "repeat").exists():
            raise ValueError("Already began the repeat")
        trial.sweep(args, info, gears)
    else:
        record(args, vote, info)


if __name__ == "__main__":
    main()
