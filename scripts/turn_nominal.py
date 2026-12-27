"""Refine the two nominal motions of the previously inspected Full Turns request 14."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import joint_records as rec
import turn_sensitivity as check

from atompile.fetch import digest
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint

study = check.experiment
ROOT = Path("runs/turn-nominal")
OUT = Path("reports/turn-nominal.json")
BASE = "ac081f038a251a4bd21aad76b4b9b287a66f620284405d79c8fa584cba58514f"
EXTRA = (0.3125, 0.15625, 0.078125, 0.0390625)


def motions(plan):
    i = 13
    result = {}
    for k in plan.config["examples"]["programs"]:
        code = plan.entries[k][i]
        m = plan.links[i, k][check.CASES.index("nominal")]
        result[code] = m
    if result != {"101": 3964, "121": 3988}:
        raise ValueError("Changed example trajectories")
    return result


def plan_for(plan):
    programs = motions(plan)
    jobs = {}
    for h in EXTRA:
        for code, m in programs.items():
            initial, brief = plan.jobs[m, 0.625]
            jobs[code, h] = replace(initial, dt=h / 1000), brief
    return jobs


def run(plan, workers, path):
    full = study.read(plan)
    jobs = plan_for(plan)
    meta = dict(
        build=transfer.compiled(),
        study=plan.source,
        script=digest(Path(__file__)),
        turns=digest(study.OUT),
        settings=[k.token for k, v in jobs.values()],
    )
    if meta["turns"] != BASE or meta["build"] != full[0]:
        raise ValueError("Require the same integrator build and completed timestep panel")
    key = fingerprint(meta)

    def one(index, create):
        setting, brief = jobs[index]
        row = study.rt.record(ROOT, key, setting, brief, plan.mesh, create=create)
        if create:
            print(index, row["status"], row["peak_reaction_nn"], flush=True)
        return row

    records = rec.collect(ROOT, meta, list(jobs), one, workers)
    if workers:
        return
    proof = dict(origin=meta, raw=records, results=interpret(plan, records))
    rec.ensure(path, proof, True)
    print(path, digest(path))


def interpret(plan, records):
    _, prior = study.read(plan)
    jobs = plan_for(plan)
    new = dict(zip(jobs, records, strict=True))
    summary = {}
    for code, m in motions(plan).items():
        scores = []
        previous = None
        for h in (*plan.config["examples"]["steps_fs"], *EXTRA):
            if h in EXTRA:
                setting, brief = jobs[code, h]
                row = study.rt.regrade(new[code, h], setting, brief, plan.mesh)
                passed = row["admissible"]
                current = dict(
                    passed=passed,
                    reaction_nn=row["peak_reaction_nn"],
                    work=row["delivery_fraction"],
                    clearance=row["min_r_over_sigma"],
                    failure="+".join(check.turn_live.failures(row, brief)),
                )
            else:
                grade = check.grade(plan, 13, m, h, prior[m, h])
                current = {
                    k: grade[k] for k in ("passed", "reaction_nn", "work", "clearance", "failure")
                }
            score = None if previous is None else current["reaction_nn"] - previous["reaction_nn"]
            if current["passed"] == bool(current["failure"]):
                raise ValueError("Changed failure definition")
            scores.append(dict(dt_fs=h, delta_reaction_nn=score, **current))
            previous = current
        summary[code] = scores
    return summary


def validate(plan, path):
    record = rec.load(path)
    meta = record["origin"]
    if (
        meta["script"] != digest(Path(__file__))
        or digest(study.OUT) != BASE
        or meta["turns"] != BASE
        or meta["build"] != study.read(plan)[0]
        or meta["study"] != plan.source
        or meta["settings"] != [k.token for k, v in plan_for(plan).values()]
        or record["results"] != interpret(plan, record["raw"])
    ):
        raise ValueError("Different example or integrator")
    print(digest(path))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=study.DATA)
    cli.add_argument("--out", type=Path, default=OUT)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--workers", type=int, choices=range(1, 9))
    group.add_argument("--assemble", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    plan = study.Plan.load(args.dataset)
    if args.verify:
        validate(plan, args.out)
    else:
        run(plan, args.workers or 0, args.out)


if __name__ == "__main__":
    main()
