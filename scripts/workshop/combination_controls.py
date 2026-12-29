"""Lock 480 locations and loads, or reconstruct the original training observations."""

import argparse
from pathlib import Path

from nanollm.workshop import combination_controls as t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "train"])
    p.add_argument("--root", type=Path, default=t.sweep.DEFAULT)
    p.add_argument("--plan")
    p.add_argument("--reserve-gb", type=float, default=1)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--record", action="store_true")
    opts.add_argument("--verify", action="store_true")
    args = p.parse_args()
    t.a.m.f.budget(t.PLAN.parent, args.reserve_gb, 20_000_000)
    if args.mode == "plan":
        if args.plan is not None:
            p.error("No input digest for a new plan")
        t.sweep.record(t.PLAN, t.plan(), args.verify)
    else:
        t.sweep.record(t.REPORT, t.train(args.root, args.plan, args.verify), args.verify)
        t.observations("train", t.digest(t.REPORT))


if __name__ == "__main__":
    main()
