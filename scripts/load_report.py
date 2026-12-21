"""Verify the matched load sequences and export the complete work and outcome table."""

import argparse
from pathlib import Path

from atompile import duty
from atompile.fetch import atomic_json
from nanollm.gears import duty_trials as study

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--examples", type=Path, default=study.PORTABLE)
    parser.add_argument("--dest", type=Path, default=duty.ROOT)
    parser.add_argument("--report", type=Path, default=Path("reports/duty.json"))
    parser.add_argument(
        "--verify", action="store_true", help="Repeat the audit from the exported table"
    )
    args = parser.parse_args()
    if args.verify:
        report = duty.validate(args.dest)["report"]
        if report != study.read(args.report):
            raise ValueError("Changed load summary")
    else:
        report = duty.build(args.root, args.examples, args.dest)
        atomic_json(args.report, report)
    effect = report["primary"]
    print(report["trajectories"], "runs", report["steps"], "steps")
    print(
        effect["left"],
        "minus",
        effect["right"],
        effect["mean_credit_difference"],
        effect["paired_interval"],
    )
