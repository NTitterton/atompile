"""Produce supervision, play and validation outcomes for complete gear programs."""

import argparse
from pathlib import Path

from nanollm.library import physical

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=physical.ROOT)
    p.add_argument("--roles", nargs="+", choices=physical.ROLES, default=physical.ROLES)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    physical.run(args.root, args.roles, 0 if args.verify else args.workers)
