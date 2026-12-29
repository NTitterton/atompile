"""Recalculate the angle transfer study or check its published arithmetic."""

import argparse
from pathlib import Path

from nanollm.workshop import angle_transfer as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--tables", required=True)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    p.add_argument("--root", type=Path, default=study.m.ROOT)
    p.add_argument("--prior", type=Path, default=study.m.s.DEFAULT)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument(
        "--reserve-gb",
        type=float,
        default=10,
        help="Accepted for compatibility. The angle tables are read-only.",
    )
    choice = p.add_mutually_exclusive_group(required=True)
    for mode in ("record", "verify", "check"):
        choice.add_argument("--" + mode, action="store_true")
    args = p.parse_args()
    if args.check:
        study.check(args.plan, args.tables)
    else:
        study.run(args)


if __name__ == "__main__":
    main()
