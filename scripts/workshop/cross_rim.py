"""Repeat the two Fixed Rim endpoints while varying three aspects of their test."""

import argparse
from pathlib import Path

from nanollm.workshop import rim_cross_scores as scores

x = scores.x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("measure", "repeat", "record", "verify", "check"))
    p.add_argument("--root", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=12)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=x.SIZE)
    args = p.parse_args()
    if args.phase == "check":
        if args.root or args.archive:
            p.error("Offline check uses the reports alone")
        result = scores.check()
    elif not args.root:
        p.error("Supply --root for the measurements")
    elif args.phase in ("measure", "repeat"):
        if args.archive:
            p.error("The measurements require only the fixed protocol")
        x.run(
            args.root,
            args.start,
            args.end,
            args.workers,
            args.reserve_gb,
            repeat=args.phase == "repeat",
        )
        return
    else:
        if not args.archive or (args.start, args.end) != (0, x.SIZE):
            p.error("Use a full run and supply the Fixed Rim --archive")
        x.a.m.f.budget(scores.RESULT.parent, args.output_reserve_gb, 2 * scores.LIMIT)
        result = scores.pack(args.root, args.archive, args.phase == "verify")
    print(result["contacts"], result["reproduced"], result["changes"]["gap"]["average"])


if __name__ == "__main__":
    main()
