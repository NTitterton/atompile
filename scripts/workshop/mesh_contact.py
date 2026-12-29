"""Repeat coupled loaded-gear measurements. Trial intervals are disjoint by input angle."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import mesh_trials as t


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*t.STAGES, "pack", "verify", "check"))
    p.add_argument("--plan", required=True)
    p.add_argument("--root", type=Path, default=t.ROOT)
    p.add_argument("--out", type=Path, default=t.REPORT)
    p.add_argument("--records", type=Path, default=t.RAW)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=256)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    p.add_argument("--library", type=Path, default=t.pair.stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=12.0)
    p.add_argument("--output-reserve-gb", type=float, default=10.0)
    args = p.parse_args()
    if args.stage in t.STAGES:
        t.run(args)
    elif (args.start, args.end) != (0, 256):
        p.error("Require all 256 angles to read or combine the measurements")
    else:
        t.archive(args)


if __name__ == "__main__":
    main()
