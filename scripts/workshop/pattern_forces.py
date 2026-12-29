"""Write or repeat a complete set of signed Whole Pattern torque curves."""

import argparse
from pathlib import Path

from nanollm.workshop import pattern_sweeps as g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("pilot", "train", "test"))
    p.add_argument("--root", type=Path, default=g.DEFAULT)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--pilot")
    p.add_argument("--choices")
    op = p.add_mutually_exclusive_group(required=True)
    for mode in ("record", "verify", "pack", "check"):
        op.add_argument("--" + mode, action="store_true")
    args = p.parse_args()
    target = args.part
    if target == "pilot":
        if args.pack or args.check or args.pilot or args.choices:
            p.error("Use record or verify with no scores")
        g.a.m.f.budget(g.f.FIXED.parent, args.reserve_gb, 1000000)
        g.record(g.f.FIXED, g.f.pilot(g.LEDGER), args.verify)
        return
    meta = g.processed(target, args.pilot, args.choices)
    if args.record or args.verify:
        g.sweep(args.root, target, meta, args.workers, args.reserve_gb, args.verify)
    else:
        dest = g.f.REPORTS[target]
        g.a.m.f.budget(dest.parent, args.reserve_gb, 1000000)
        g.record(dest, g.receipt(args.root, target, meta), args.check)
        g.validate(args.root, target, g.digest(dest))


if __name__ == "__main__":
    main()
