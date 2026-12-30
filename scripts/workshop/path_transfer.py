"""Test changes of optimal tooth pattern at previously unused positions."""

import argparse
from pathlib import Path

from nanollm.workshop import path_transfer as t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("measure", "repeat", "record", "verify", "check"))
    p.add_argument("--plan", required=True)
    p.add_argument("--root", type=Path, default=t.ROOT)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args()
    if args.phase in ("measure", "repeat"):
        t.run(args.root, args.plan, args.workers, args.phase == "repeat", args.reserve_gb)
    else:
        t.pack(
            None if args.phase == "check" else args.root,
            args.plan,
            args.phase != "record",
            args.reserve_gb,
        )


if __name__ == "__main__":
    main()
