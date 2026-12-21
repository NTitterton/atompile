"""Relax the two mobile rims at a chosen time of their rigid-motion run."""

import argparse
from pathlib import Path

from nanollm.gears.segment import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--dest", type=Path, default=Path("runs/flexible"))
    args = parser.parse_args()
    for root in args.pairs:
        report = prepare(root, args.start, args.dest / root.name)
        print(root, report["converged"], report["after"], flush=True)
        if not report["converged"]:
            raise SystemExit("Failed to relax this pose")
