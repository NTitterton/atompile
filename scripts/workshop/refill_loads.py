"""Test all restorations and the Two Atoms exchange nominees on all eight signed service loads."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import refill_loads as grade
from atompile.fetch import digest
from nanollm.workshop import two_atoms as generate

if __package__:
    from . import restore_loads as run
else:
    import restore_loads as run

s, e = grade.s, grade.s.e
trial, old = run.trial, generate.elastic
op, rig, encode = run.op, run.rig, run.encode
OUT = s.RESULT
RAW = OUT.with_suffix(".json.gz")


def identity(report):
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
        grade.contest,
        grade.prior,
        s,
        e,
    )
    return dict(
        version="refill-loads-1",
        protocol=s.PIN,
        menus=report["menus"],
        **{k: report[k] for k in ("search", "plan", "picks", "controls", "tickets", "complete")},
        library=trial.p.original.LIBRARY,
        runner=digest(Path(__file__)),
        code={
            Path(m.__file__)
            .resolve()
            .relative_to(Path(__file__).resolve().parents[2])
            .as_posix(): digest(Path(m.__file__))
            for m in modules
        },
        solver=generate.source(),
    )


def geometry(report):
    jobs = report["jobs"]
    stock, roots = s.inputs()
    calibration = roots[s.START]["calibration"]
    if report["source"] != generate.source():
        raise ValueError("Use the registered Two Atoms solver")
    ref = old.start()[0]
    driver, body = old.p.c.stock()
    original = body.build(ref["removed"]).part
    settings = trial.settings()
    surface = trial.old.plan.service.exterior(original)
    drawings, gears, profiles = {}, {}, {}
    for name, job in jobs.items():
        ids = job["removed"]
        carbon = job["carbon_sha256"]
        variant = body.build(ids)
        mesh = old.f.parts.Mesh(driver, variant.part)
        desc = old.f.describe(old.f.Rig(name, mesh))
        if (
            not stock.witness(ids)
            or carbon != e.cut.edge.stamp(ids)
            or name != "refill-" + carbon[:12]
            or (*old.p.composition(variant.part), desc["mass_mDa"]) != s.formula(job["group"])
            or len(ids) != len(stock.original) + 35 - job["net"]
            or any(
                desc[k] != ref[k] for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
            or not np.array_equal(trial.old.plan.service.exterior(variant.part), surface)
            or len(variant.caps) != job["caps"]
            or variant.checks["center_change_angstrom"] != job["center_change_A"]
            or job["k_A2"] is None
            or s.predictions(calibration, job["k_A2"]) != job["angles_mdeg"]
            or old.stiffness(variant.part) != job["k_A2"]
        ):
            raise ValueError("Different material, exposure, exterior or stiffness")
        drawings[name] = dict(
            **desc,
            removed=ids,
            carbon_sha256=carbon,
            novel=stock.witness(ids),
            caps=job["caps"],
            center_change_A=job["center_change_A"],
        )
        profiles[name] = dict(
            mass_mDa=desc["mass_mDa"],
            follower_atoms=desc["follower_atoms"],
            fallback=False,
            estimates=trial.score.estimates(calibration, job),
        )
        gears[name] = variant.part
    if (
        not gears
        or encode(op.fixtures(gears)) != encode(settings["fields"])
        or len({x["follower"] for x in drawings.values()}) != len(gears)
    ):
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
    parser.add_argument("--picks", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/refill-loads"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    args.plan = args.picks
    args.level = trial.old.LEVEL
    vote = grade.panel(args.questions, args.picks)
    info, gears = geometry(vote)
    args.source = identity(vote)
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
