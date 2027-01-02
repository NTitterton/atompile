"""Test a three-site rule in a series of matched direct launches."""

import argparse
from pathlib import Path

from nanollm.workshop import three_neighbors as tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "check-controls",
            "control",
            "draw",
            "redraw",
            *tool.m.PHASES,
            "record",
            "verify",
            "check",
        ),
    )
    parser.add_argument("--previous")
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path, default=Path("runs/three-neighbors"))
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    args = parser.parse_args()
    draft = args.phase in ("draw", "redraw")
    reference = args.phase in ("check-controls", "control")
    if draft != (args.previous is not None) or (draft or reference) != (args.plan is None):
        parser.error("Use --previous to draw and --plan for motion. Controls take neither.")
    if reference:
        print(tool.calibration(args.workers, args.phase == "control"))
    elif draft:
        tool.draw(args.previous, args.phase == "redraw", args.reserve_gb)
    elif args.phase in tool.m.PHASES:
        tool.run(args.phase, args.plan, args.root, args.workers, args.reserve_gb)
    else:
        tool.archive(args.phase, args.plan, args.root, args.reserve_gb)


if __name__ == "__main__":
    main()
