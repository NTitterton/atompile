"""Recompute work, pass gates and paired intervals for the free-shaft study."""

import argparse
from pathlib import Path

from atompile import torque
from atompile.fetch import atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=torque.study.ROOT)
    p.add_argument("--export", type=Path, default=torque.ROOT)
    p.add_argument("--report", type=Path, default=torque.REPORT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument(
        "--check-running",
        action="store_true",
        help="Validate the available trials without publishing an incomplete result",
    )
    args = p.parse_args()
    if args.check_running:
        plan, rows = torque.collect(args.root, partial=True)
        print("Validated", len(rows), "measurements")
    else:
        if args.verify:
            result = torque.validate(args.export)["report"]
            if result != torque.study.read(args.report):
                raise ValueError("Unexpected public report")
        else:
            result = torque.build(args.root, args.export)
            atomic_json(args.report, result)
        for name, row in result["designs"].items():
            print(name, row["torque"]["passed"], "of", row["torque"]["trials"])
        print(result["contrasts"]["adjusted_vs_original"])
