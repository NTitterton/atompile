"""Recover load allocations from the original free-rim measurements."""

import argparse
from pathlib import Path

from nanollm.workshop import shared_load as s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"), help="Parent of rim-arcs/")
    p.add_argument("--reserve-gb", type=float, default=10)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--record", action="store_true")
    choice.add_argument("--verify", action="store_true")
    choice.add_argument("--check", metavar="SHA256")
    args = p.parse_args()
    if args.check:
        s.check(args.check)
    else:
        if args.record and (s.PLAN.exists() or s.PLAN.is_symlink()):
            p.error("Use a fresh result path")
        s.points.p.archive.runs.budget(s.PLAN.parent, args.reserve_gb, s.LIMIT)
        result = s.solve(args.root, args.verify)
        s.write_once(s.PLAN, s.points.p.archive.c.encode(result), args.verify)
        s.check(s.digest(s.PLAN))
    print(s.digest(s.PLAN))


if __name__ == "__main__":
    main()
