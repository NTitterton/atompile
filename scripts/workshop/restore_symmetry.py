"""Revert every subset of the changed teeth and account for the resulting starts."""

import argparse
from pathlib import Path

from nanollm.workshop import restore_symmetry as tool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("plan", "confirm", *tool.PHASES, "record", "verify", "check")
    )
    parser.add_argument("--plan")
    parser.add_argument("--result")
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--root", type=Path, default=Path("runs/restore-symmetry"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=8.3)
    args = parser.parse_args(argv)
    if (args.result is None) != (args.phase != "check"):
        parser.error("Supply --result only to check the public result")
    if args.limit and args.phase not in tool.PHASES:
        parser.error("Only a traversal accepts --limit")
    if args.phase in ("plan", "confirm"):
        if args.plan is not None:
            parser.error("Use --plan only after confirming the panel")
        tool.prepare(args.phase == "confirm", args.output_reserve_gb)
    elif not args.plan:
        parser.error("Supply the plan digest")
    elif args.phase in tool.PHASES:
        tool.measure(
            args.phase, args.plan, args.root, args.fields, args.workers, args.reserve_gb, args.limit
        )
    else:
        tool.archive(args.phase, args.plan, args.root, args.output_reserve_gb, args.result)


if __name__ == "__main__":
    main()
