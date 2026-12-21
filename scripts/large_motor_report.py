"""Independently validate every torque-driven S16-S32 run and its paired speed control."""

import argparse
from pathlib import Path

from atompile import large_motor as study
from nanollm.gears import tournament

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=study.study.ROOT)
    p.add_argument("--dest", type=Path, default=study.ROOT)
    p.add_argument("--report", type=Path, default=study.REPORT)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--portable", action="store_true")
    args = p.parse_args()
    if args.portable and not args.verify:
        p.error("Portable checks require --verify")
    if args.verify and not args.report.exists():
        p.error("Missing report")
    result = (
        study.check(args.dest, portable=args.portable)["report"]
        if args.verify
        else study.build(args.source, args.dest)
    )
    tournament.save(args.report, result)
    print(result["primary"])
    for name, values in result["by_mode"]["warm"].items():
        print(name, values["passes"], values["mean_credit"], values["actual_turns"])
