"""Repeat the registered 1,070 pN nm single-step test on the restored wheels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import restore_loads as grade
from atompile.fetch import digest
from nanollm.workshop import restored_paths as study

if __package__:
    from . import all_cuts as reference
else:
    import all_cuts as reference

r, players = study.rule, grade.players
trial = reference.experiment
op, rig, encode = trial.op, trial.rig, trial.encode
OUT = Path("reports/restored-paths.json")
RAW = Path("reports/restored-paths.json.gz")


def engine(path, cfg):
    library = path.resolve(strict=True)
    if (
        not library.is_file()
        or cfg["engine"] != trial.p.original.LIBRARY
        or digest(library) != cfg["engine"]
    ):
        raise ValueError("Unexpected force engine")
    return library


def identity(picks, pin):
    modules = (
        trial,
        reference,
        trial.a,
        trial.static,
        op,
        trial.p,
        rig,
        trial.score,
        trial.old,
        study,
        study.original,
        r,
        players,
        grade,
    )
    return dict(
        version="restored-paths-1",
        protocol=r.PIN,
        choices=pin,
        inventory=picks["inventory"],
        library=trial.p.original.LIBRARY,
        runner=digest(Path(__file__)),
        code={
            Path(m.__file__)
            .resolve()
            .relative_to(Path(__file__).resolve().parents[2])
            .as_posix(): digest(Path(m.__file__))
            for m in modules
        },
    )


def prior(cfg):
    """Rescore all eleven original Four Cuts designs before interpreting the new ones."""
    spec = cfg["sources"]["reports/four-cuts.json"]
    panel, ballot = trial.vote.locked(cfg["sources"]["reports/four-cuts-choices.json"])
    initial, gears = trial.geometry(panel, ballot)
    history = reference.known(spec, ballot["jobs"], initial)
    if len(history) != 11 or set(history) != set(gears):
        raise ValueError("Changed controls")
    return initial, gears, history


def geometry(f, rows, jobs):
    now, old, driver, body = study.inputs()
    if r.encode(f) != r.encode(now):
        raise ValueError("Changed lattice features")
    original = body.build(old).part
    baseline = study.original.start()[0]
    settings = trial.settings()
    historic = study.original.read(study.original.PLAN)["drawings"]["four"]
    forbidden = {v["carbon_sha256"] for v in historic if v["status"] == "eligible"}
    indexed = {tuple(v["paths"]): v for v in rows if v["status"] == "eligible"}
    drawings, gears, profiles = {}, {}, {}
    for name, job in jobs.items():
        action = job["paths"]
        if players.name(action) != name or tuple(action) not in indexed:
            raise ValueError("Missing placement or invalid ID")
        rec = indexed[tuple(action)]
        part, ids = study.reconstruct(action)
        mesh = study.original.f.parts.Mesh(driver, part.part)
        desc = study.original.f.describe(study.original.f.Rig(name, mesh))
        if (
            rec["carbon_sha256"] != r.cut.edge.stamp(ids)
            or rec["carbon_sha256"] != job["carbon_sha256"]
            or rec["carbon_sha256"] in forbidden
            or len(part.caps) != rec["caps"]
            or part.checks["center_change_angstrom"] != rec["drift_A"]
            or any(
                desc[k] != baseline[k]
                for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
            or desc["mass_mDa"] != r.MASS
            or not np.array_equal(
                trial.old.plan.service.exterior(original),
                trial.old.plan.service.exterior(part.part),
            )
            or study.original.stiffness(part.part) != rec["k_A2"]
        ):
            raise ValueError("Different body, stiffness, surface or formula")
        drawings[name] = dict(
            **desc,
            removed=ids,
            carbon_sha256=rec["carbon_sha256"],
            caps=rec["caps"],
            center_change_A=rec["drift_A"],
            paths=action,
        )
        profiles[name] = dict(
            mass_mDa=r.MASS,
            follower_atoms=desc["follower_atoms"],
            fallback=rec["k_A2"] is None,
            estimates=trial.score.estimates(f, rec),
        )
        gears[name] = part.part
    if (
        not gears
        or encode(op.fixtures(gears)) != encode(settings["fields"])
        or len({x["follower"] for x in drawings.values()}) != len(gears)
    ):
        raise ValueError("Changed fixture, duplicate follower or empty ballot")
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
        detail = trial.a.evaluate(row, r.cut.TORQUE, profile, info["fields"], info["limits"])
        results[k] = dict(**detail, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])
        states += sum(x["record"] is not None for x in trial.static.states(row).values())
    decision = grade.grade(picks, info["drawings"], results)
    return dict(
        drawings=info["drawings"],
        states=states,
        repeated=states,
        jobs=info["jobs"],
        nominal_pN_nm=r.cut.TORQUE,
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
    parser.add_argument(
        "mode",
        choices=("reference", "control", "inputs", *trial.PHASES, "record", "verify", "check"),
    )
    parser.add_argument("--choices")
    parser.add_argument("--root", type=Path, default=Path("runs/restored-loads"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    args.level = trial.old.LEVEL
    cfg = r.config()
    if args.mode in (*trial.PHASES, "control"):
        args.library = engine(args.library, cfg)
        rig.accessible(args.root, False, args.reserve_gb)
    if args.mode in ("reference", "control"):
        info, gears, history = prior(cfg)
        print(
            "reference",
            len(history),
            sum(
                v["record"] is not None
                for x in history.values()
                for v in trial.static.states(x).values()
            ),
        )
        if args.mode == "control":
            reference.control(
                args, gears, history, info, cfg["sources"]["reports/four-cuts-choices.json"]
            )
        return
    if not args.choices:
        parser.error("Supply --choices for the registered nominations")
    args.plan = args.choices
    picks = players.locked(args.plan)
    f, records = r.locked(picks["inventory"])
    info, gears = geometry(f, records, picks["jobs"])
    args.source = identity(picks, args.plan)
    if args.mode == "inputs":
        print(r.stamp(args.source), len(gears), {len(x.atoms) for x in gears.values()})
    elif args.mode in trial.PHASES:
        if args.mode == "measure" and (args.root / "repeat").exists():
            raise ValueError("Repeat already started")
        trial.sweep(args, info, gears)
    else:
        record(args, picks, info)


if __name__ == "__main__":
    main()
