"""Lock supervised targets, materialize controls and recover every training reward."""

import argparse
from pathlib import Path

from nanollm.workshop import pattern_teacher as t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=t.sweeps.DEFAULT)
    p.add_argument("--training", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = t.build(args.root, args.training, args.workers, args.verify)
    t.a.m.f.budget(t.REPORT.parent, args.reserve_gb, 5_000_000)
    t.sweeps.record(t.REPORT, data, args.verify)
    t.rewards(args.root, t.sweeps.digest(t.REPORT))


if __name__ == "__main__":
    main()
