"""Recompute the fine fields for every omitted one- or two-tooth edit."""

import argparse
from pathlib import Path

from nanollm.workshop import rim_survey as tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["plan", "review", "control", *tool.PHASES, "record", "verify", "check"]
    )
    parser.add_argument("--plan")
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--root", type=Path, default=Path("runs/rim-survey"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reserve-gb", type=float, default=12.0)
    parser.add_argument("--output-reserve-gb", type=float, default=8.25)
    args = parser.parse_args()
    if args.phase == "control":
        tool.controls(args.fields)
    elif args.phase in ("plan", "review"):
        tool.prepare(args.phase == "review", args.output_reserve_gb)
    elif not args.plan:
        parser.error("Supply the registered plan digest")
    elif args.phase in tool.PHASES:
        tool.run(args.phase, args.plan, args.root, args.fields, args.workers, args.reserve_gb)
    else:
        tool.archive(args.phase, args.plan, args.root, args.output_reserve_gb)


if __name__ == "__main__":
    main()
