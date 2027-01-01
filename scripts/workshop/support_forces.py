"""Run the separate panel of 16 paired support drawings under eight signed loads."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import support_forces as panel
from atompile.fetch import digest

if __package__:
    from . import restore_loads as run
else:
    import restore_loads as run

p, trial = panel.p, run.trial
op, rig, encode = run.op, run.rig, run.encode
OUT = Path("reports/support-forces.json")
RAW = Path("reports/support-forces.json.gz")


def identity(plan, picks, doc):
    modules = (run, panel, panel.study, p)
    return dict(
        version="support-forces-1",
        protocol=p.PIN,
        questions=plan,
        choices=picks,
        runner=digest(Path(__file__)),
        code={
            Path(m.__file__)
            .resolve()
            .relative_to(Path(__file__).resolve().parents[2])
            .as_posix(): digest(Path(m.__file__))
            for m in modules
        },
        reference=run.identity(doc, picks),
    )


def evaluate(test, votes, info, raw, pin):
    if set(raw) != set(info["jobs"]):
        raise ValueError("Missing force measurements")
    results = {}
    states = 0
    for k, row in raw.items():
        if row["name"] != k or row["plan"] != pin or row["level"] != trial.old.LEVEL:
            raise ValueError("Different force cell")
        profile = info["profiles"][k]
        detail = trial.a.evaluate(row, p.cut.TORQUE, profile, info["fields"], info["limits"])
        results[k] = dict(**detail, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])
        states += sum(v["record"] is not None for v in trial.static.states(row).values())
    scores = panel.grade(test, votes, info["jobs"], info["drawings"], results)
    return dict(
        drawings=info["drawings"],
        states=states,
        repeated=states,
        jobs=info["jobs"],
        nominal_pN_nm=p.cut.TORQUE,
        results=results,
        decision=scores,
    )


def record(args, test, votes, info):
    create = args.mode == "record"
    if any(path.is_symlink() or create and path.exists() for path in (OUT, RAW)):
        raise ValueError("Use fresh output files")
    if create:
        rig.f.budget(OUT.parent, args.output_reserve_gb, 2 * op.LIMIT)
    rows = None if args.mode == "check" else trial.collect(args, info["jobs"])
    data = op.archive(RAW, rows, create)
    doc = dict(**args.source, raw=digest(RAW), **evaluate(test, votes, info, data, args.plan))
    op.write_once(OUT, encode(doc), not create)
    print(digest(OUT), doc["states"], doc["decision"]["totals"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", *trial.PHASES, "record", "verify", "check"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/support-forces"))
    parser.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    args.level = trial.old.LEVEL
    args.plan = args.choices
    doc, board, votes, f, rows = panel.study.outcomes(args.questions, args.choices)
    test = board["test"]
    jobs = panel.selection(test, rows)
    info, gears = run.geometry(f, rows, jobs)
    args.source = identity(args.questions, args.choices, doc)
    if args.mode == "inputs":
        print(p.stamp(args.source), len(gears), {len(x.atoms) for x in gears.values()})
    elif args.mode in trial.PHASES:
        args.library = run.engine(args.library, p.inventory.config())
        rig.accessible(args.root, False, args.reserve_gb)
        if args.mode == "measure" and (args.root / "repeat").exists():
            raise ValueError("Second pass already started")
        trial.sweep(args, info, gears)
    else:
        record(args, test, votes, info)


if __name__ == "__main__":
    main()
