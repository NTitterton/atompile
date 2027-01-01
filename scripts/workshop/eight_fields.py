"""Reproduce coarse trajectories or the joint fine test after publishing the choices."""

import argparse
from pathlib import Path

from nanollm.workshop import eight_fields as s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("coarse", "fine"))
    parser.add_argument(
        "phase", choices=("control", "measure", "repeat", "record", "verify", "check")
    )
    parser.add_argument("--picks")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--reserve-gb", type=float, default=12)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.phase in ("control", "measure", "repeat") and args.fields is None:
        parser.error("Specify --fields for simulation")
    if args.phase == "control":
        s.trial(args.mode, args.fields, args.workers)
        return
    if args.picks is None or args.phase != "check" and args.root is None:
        parser.error("Supply the trajectory digest and working folder")
    if args.phase in s.PHASES:
        s.measure(
            args.mode, args.phase, args.picks, args.root, args.fields, args.workers, args.reserve_gb
        )
    else:
        s.archive(args.mode, args.phase, args.picks, args.root, args.output_reserve_gb)


if __name__ == "__main__":
    main()
