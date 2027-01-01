"""Apply the registered signed torque and return test to the nominated two-bridge wheels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import bridge_forces as panel
from atompile.fetch import digest
from nanollm.workshop import two_bridges as build

if __package__:
    from . import restore_loads as run
else:
    import restore_loads as run

s, b, screen = panel.s, panel.b, panel.screen
study, trial = build.model, run.trial
op, rig, encode = run.op, run.rig, run.encode
OUT = Path("reports/two-bridges.json")
RAW = Path("reports/two-bridges.json.gz")


def identity(pin, doc):
    modules = (
        run,
        study,
        study.original,
        build,
        trial,
        trial.a,
        trial.static,
        op,
        trial.p,
        rig,
        trial.score,
        trial.old,
        panel,
    )
    return dict(
        version="two-bridges-1",
        protocol=b.PIN,
        screen=pin,
        choices=doc["picks"],
        runner=digest(Path(__file__)),
        library=b.config()["engine"],
        code={
            m.__name__.removeprefix("scripts.workshop."): digest(Path(m.__file__)) for m in modules
        },
        rankings=screen.source(),
    )


def geometry(f, doc):
    panel.prepare(doc)
    current, old, driver, body, _, _ = build.bank()
    if b.stamp(f) != b.stamp(current):
        raise ValueError("Changed parent gear")
    original = body.build(old).part
    baseline = study.original.start()[0]
    settings = trial.settings()
    external = trial.old.plan.service.exterior(original)
    jobs = doc["force_jobs"]
    drawings, gears, profiles = {}, {}, {}
    for name, job in jobs.items():
        part, sites = build.drawing(job["level"], job["paths"])
        mesh = study.original.f.parts.Mesh(driver, part.part)
        desc = study.original.f.describe(study.original.f.Rig(name, mesh))
        if (
            job["carbon_sha256"] != b.rf.cut.edge.stamp(sites)
            or job["caps"] != len(part.caps)
            or job["drift_A"] != part.checks["center_change_angstrom"]
            or any(
                desc[k] != baseline[k]
                for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
            or desc["mass_mDa"] != b.MASSES[job["level"]]
            or not np.array_equal(external, trial.old.plan.service.exterior(part.part))
            or study.original.stiffness(part.part) != job["k_A2"]
        ):
            raise ValueError("Different wheel, force fixture, mass or stiffness")
        drawings[name] = dict(
            **desc,
            removed=sites,
            carbon_sha256=job["carbon_sha256"],
            caps=job["caps"],
            center_change_A=job["drift_A"],
            paths=job["paths"],
            saving=job["level"],
        )
        profiles[name] = dict(
            mass_mDa=desc["mass_mDa"],
            follower_atoms=desc["follower_atoms"],
            fallback=job["k_A2"] is None,
            estimates=trial.score.estimates(f, job),
        )
        gears[name] = part.part
    if (
        not gears
        or encode(op.fixtures(gears)) != encode(settings["fields"])
        or len({x["follower"] for x in drawings.values()}) != len(gears)
    ):
        raise ValueError("Wrong fixture or repeated follower")
    return dict(
        jobs=jobs,
        drawings=drawings,
        profiles=profiles,
        fields=settings["fields"],
        limits=settings["limits"],
    ), gears


def evaluate(doc, info, raw, pin):
    if set(raw) != set(info["jobs"]):
        raise ValueError("Missing force measurements")
    results = {}
    states = 0
    for k, row in raw.items():
        if row["name"] != k or row["plan"] != pin or row["level"] != trial.old.LEVEL:
            raise ValueError("Different force cell")
        profile = info["profiles"][k]
        detail = trial.a.evaluate(row, b.rf.cut.TORQUE, profile, info["fields"], info["limits"])
        results[k] = dict(**detail, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])
        states += sum(v["record"] is not None for v in trial.static.states(row).values())
    scores = panel.grade(doc, info["drawings"], results)
    return dict(
        drawings=info["drawings"],
        states=states,
        repeated=states,
        jobs=info["jobs"],
        nominal_pN_nm=b.rf.cut.TORQUE,
        results=results,
        decision=scores,
    )


def record(args, doc, info):
    create = args.mode == "record"
    if any(path.is_symlink() or create and path.exists() for path in (OUT, RAW)):
        raise ValueError("Use fresh output files")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    rows = None if args.mode == "check" else trial.collect(args, info["jobs"])
    data = op.archive(RAW, rows, create)
    output = dict(**args.source, raw=digest(RAW), **evaluate(doc, info, data, args.plan))
    op.write_once(OUT, encode(output), not create)
    print(
        digest(OUT),
        output["states"],
        output["decision"]["primary"],
        output["decision"]["minimum_mDa"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", *trial.PHASES, "record", "verify", "check"))
    parser.add_argument("--screen", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/bridge-forces"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    args.level = trial.old.LEVEL
    args.plan = args.screen
    doc, f = screen.locked(args.screen)
    info, gears = geometry(f, doc)
    args.source = identity(args.screen, doc)
    if args.mode == "inputs":
        print(b.stamp(args.source), len(gears), {len(x.atoms) for x in gears.values()})
    elif args.mode in trial.PHASES:
        args.library = run.engine(args.library, b.config())
        rig.accessible(args.root, False, args.reserve_gb)
        if args.mode == "measure" and (args.root / "repeat").exists():
            raise ValueError("Second pass already started")
        trial.sweep(args, info, gears)
    else:
        record(args, doc, info)


if __name__ == "__main__":
    main()
