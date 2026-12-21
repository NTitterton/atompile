"""Simulate a fixed, balanced family of teacher proposals for each training window."""

import argparse
from pathlib import Path

from nanollm.synthesis.teachers import load, teach

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/synthesis.json"))
    p.add_argument("--dest", type=Path, default=Path("runs/synthesis/teachers"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--pairs", nargs="+")
    p.add_argument("--first", type=int)
    args = p.parse_args()
    teach(load(args.config), args.dest, jobs=args.workers, pairs=args.pairs, limit=args.first)
