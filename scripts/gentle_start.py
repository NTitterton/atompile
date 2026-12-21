"""Repeat one relaxation with an explicit damped approach from unmodified CAD."""

import argparse
from pathlib import Path

from nanollm.gears.descent import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", type=Path)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--dest", type=Path, default=Path("runs/impact-staged"))
    args = p.parse_args()
    report = prepare(args.pair, args.start, args.dest / args.pair.name)
    print(args.pair, report["converged"], report["after"])
    if not report["converged"]:
        raise SystemExit("Failed to relax this pose")
