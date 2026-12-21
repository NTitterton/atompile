"""Measure the paired 32-tooth constant-torque study."""

import argparse
from pathlib import Path

from nanollm.transmission import large_motor as study

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    study.collect(args.root, workers=args.workers, verify_only=args.verify, limit=args.limit)
