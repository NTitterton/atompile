"""Reconstruct, replay, re-evaluate and grade the signed loads on every finalist."""

import argparse
from pathlib import Path

from nanollm.workshop import flexible_finals as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["control", "solve", "plan", "review", *study.STAGES, "pack", "verify", "check"],
    )
    parser.add_argument("--two")
    parser.add_argument("--eight")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reserve-gb", type=float, default=12.0)
    parser.add_argument("--output-reserve-gb", type=float, default=8.3)
    args = parser.parse_args()
    if args.stage not in ("plan", "review", "check") and args.library is None:
        parser.error("Provide the calibrated liblammps.so with --library")
    if args.stage in ("control", "solve"):
        study.control(args.library, solve=args.stage == "solve")
    elif args.stage in ("plan", "review"):
        if not args.two or not args.eight:
            parser.error("Need both field selection report hashes")
        study.register(args)
    elif not args.plan:
        parser.error("Supply the SHA-256 of the frozen flexible plan")
    elif args.stage in study.STAGES:
        study.run(args)
    else:
        study.collect(args)


if __name__ == "__main__":
    main()
