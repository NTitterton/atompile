"""Complete the missing 1 fs launches. File a plan before attempting the new starts."""

import argparse
from pathlib import Path

from nanollm.workshop import third_grid as band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("control", "plan", "review", *band.PHASES, "record", "verify", "check")
    )
    for name in ("two", "eight", "steps", "plan"):
        parser.add_argument("--" + name, help="SHA-256 of the corresponding report")
    parser.add_argument("--root", type=Path, default=Path("runs/third-grid"))
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.phase == "control":
        band.control()
    elif args.phase in ("plan", "review"):
        pins = {k: getattr(args, k) for k in ("two", "eight", "steps")}
        if not all(pins.values()):
            parser.error("Use --two, --eight and --steps for the three earlier reports")
        band.file_plan(pins, args.phase == "review")
    elif not args.plan:
        parser.error("Supply the recorded --plan digest")
    elif args.phase in band.PHASES:
        band.run(args.phase, args.root, args.plan, args.workers, args.reserve_gb)
    else:
        band.archive(args.phase, args.root, args.plan, args.output_reserve_gb)


if __name__ == "__main__":
    main()
