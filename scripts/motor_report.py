"""Verify both deployments of the paired powered and speed-controlled policies."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.library import motor_analysis, motor_fit, motor_score, physical, powered, testset
from nanollm.posttrain.continuation import Plan, options
from nanollm.synthesis import teachers

read = powered.read


def measure(study, lock, library):
    proof = read(library / "manifest.json")
    path = library / "library_motion-test.parquet"
    if (
        digest(path) != proof["files"][path.name]["sha256"]
        or proof["choice"] != read(physical.ROOT / "locked.json")
        or digest(library / "forecast.json") != digest(physical.ROOT / "test/forecast.json")
    ):
        raise ValueError("Different prescribed-speed comparison")
    motion = pq.read_table(path).to_pylist()
    data = {}
    costs = {}
    plan = read(powered.PLAN)
    inputs = study.root / "predictions.json"
    seal = read(inputs)
    parts = motor_score.dimensions()
    for role in powered.TEST:
        phase = powered.Panel.open(study.root, role, study.archive, create=False)
        data[role] = list(phase.blocks())
        for b in data[role]:
            motor_score.checked(b, plan, parts)
    for role in (*powered.TRAIN, *powered.TEST):
        path = study.root / role / "frozen.json"
        record = read(path)
        costs[role] = dict(
            windows=len(record["files"]),
            trials=record["trials"],
            steps=record["steps"],
            receipt=digest(path),
        )
    decisions = seal["decisions"]
    return dict(
        version=plan["version"],
        plan=plan,
        forecasts=digest(inputs),
        adapter=seal["adapter"],
        choice=lock,
        training=testset.training(study.root),
        library=digest(library / "manifest.json"),
        physical=costs,
        results=motor_analysis.summarize(plan, study.cfg, data["test"], data["refine"], decisions),
        speed=motor_analysis.speed_control(study.cfg, plan, data["test"], decisions, motion),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--library", type=Path, default=Path("artifacts/atompile/library"))
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    study, constant = motor_fit.training(Plan.make(args))
    lock = study.lock()
    motor_fit.check(study, constant, lock)
    report = measure(study, lock, args.library)
    if args.verify and not powered.REPORT.exists():
        raise ValueError("Missing analysis receipt")
    teachers.persist(powered.REPORT, report)
    print(report["results"]["primary"])
    if args.export:
        from atompile import powered as release

        if not args.verify:
            p.error("Use --verify before packaging")
        release.build(study, report, args.library, args.export)
