"""Validate, run or rescore the fixed compact-drive challenge."""

import argparse
from pathlib import Path

from nanollm.workshop import compact_drive as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("plan", *run.drive.STAGES, "pack", "verify", "check", "grade")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--plan")
    p.add_argument("--motion")
    p.add_argument("--balance")
    p.add_argument("--mount", choices=run.task.MOUNTS)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if bool(args.record or args.verify) != (args.action in ("plan", "grade")):
        p.error("Specify --record or --verify for the plan and joint grade only")
    if (args.action in run.drive.STAGES) != (args.mount is not None):
        p.error("Choose a mounting for each measurement pass only")
    run.main(args)


if __name__ == "__main__":
    main()
