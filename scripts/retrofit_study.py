"""Simulate edits on the held-out installations. Resume from verified per-edit records."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import retrofit_policy as policy
from nanollm.gears import retrofit_study as lab


def run(a):
    if a.workers < 1:
        raise ValueError("A positive worker count is required")
    plan, recipe, sha = lab.check_plan(
        a.parent, a.root, a.config, a.plan_sha256, create=a.stage in ("stock", "controls")
    )
    if a.stage in ("stock", "controls"):
        tasks = lab.inputs(recipe, stock=a.stage == "stock")
        print("Preparing", len(tasks), "tests", sha, flush=True)
        lab.measure(a.root, plan, sha, tasks, short=True, workers=a.workers)
        return
    designer = None
    if a.stage == "predict":
        from nanollm.posttrain.inference import Designer

        designer = Designer.open(a.adapter, assembly=True)
    ranks = policy.record(plan, recipe, a.root, sha, a.adapter, designer=designer)
    if a.stage == "predict":
        return
    cells = lab.inputs(recipe, ranks)
    if a.stage == "screen":
        lab.measure(a.root, plan, sha, cells, short=True, workers=a.workers)
        return
    short, tested = lab.measure(a.root, plan, sha, cells, short=True)
    picks, tasks = policy.select(recipe, ranks, short)
    prediction = digest(a.root / "policy.json")
    scope = dict(
        study=sha,
        policy=prediction,
        short=tested,
        selections=picks,
        rule=digest(Path(policy.__file__)),
    )
    decision = lab.write_once(a.root / "locked.json", scope, create=a.stage == "qualify")
    if a.stage == "qualify":
        lab.measure(a.root, plan, decision, tasks, short=False, workers=a.workers)
        return
    long, cycles = lab.measure(a.root, plan, decision, tasks, short=False)
    if tested["build"] != cycles["build"]:
        raise ValueError("Changed simulator between screening and qualification")
    tables = policy.summarize(plan, recipe, picks, long)
    outcome = dict(
        config=recipe["config"],
        plan=a.plan_sha256,
        study=sha,
        policy=prediction,
        lock=decision,
        short=tested,
        cycles=cycles,
        anchors=tables,
    )
    lab.write_once(a.report, outcome, create=a.stage == "report")
    for key, v in tables.items():
        print(key, v["contrasts"]["model_8_vs_uniform_8"]["delivery"])
    if a.export:
        from atompile.retrofit import build

        build(a.export, a.root, plan, recipe, ranks, picks, short, long, outcome)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("stock", "controls", "predict", "screen", "qualify", "report", "verify")
    )
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--parent", type=Path, default=Path("runs/transfer"))
    p.add_argument("--root", type=Path, default=Path("runs/retrofit"))
    p.add_argument("--config", type=Path, default=Path("configs/retrofit.json"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-assembly"))
    p.add_argument("--report", type=Path, default=Path("reports/retrofit.json"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    if a.export and a.stage not in ("report", "verify"):
        p.error("Only completed studies can be exported")
    run(a)
