"""Compare a five-edit wheel with its parent and Uniform using all three time steps."""

import argparse
from pathlib import Path

from nanollm.workshop import five_edits as band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("control", "plan", "review", *band.PHASES, "record", "verify", "check")
    )
    for name in ("third", "plan"):
        parser.add_argument("--" + name, help="SHA-256 of the corresponding report")
    parser.add_argument("--root", type=Path, default=Path("runs/five-edits"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.phase == "control":
        band.control()
    elif args.phase in ("plan", "review"):
        band.file_plan(args.phase == "review")
    elif not args.plan:
        parser.error("Supply the recorded --plan digest")
    elif args.phase in band.PHASES:
        band.run(args.phase, args.root, args.plan, args.workers, args.reserve_gb)
    elif not args.third:
        parser.error("Supply --third with the Third Grid result digest")
    else:
        band.archive(args.phase, args.root, args.plan, args.third, args.output_reserve_gb)


if __name__ == "__main__":
    main()
