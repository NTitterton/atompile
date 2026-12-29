"""Measure each action under two sets of eight torques, then independently repeat."""

import argparse
from pathlib import Path

from nanollm.workshop import exchange_jobs as j


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=j.q.PARTS)
    a.add_argument("mode", choices=("record", "repeat", "check"))
    a.add_argument("--inventory", required=True)
    a.add_argument("--choices")
    a.add_argument("--workers", default=1, type=int, choices=range(1, 17))
    a.add_argument("--reserve-gb", type=float, default=1)
    a.add_argument("--output-reserve-gb", type=float, default=1)
    a.add_argument("--root", type=Path, default=j.ROOT)
    args = a.parse_args()
    j.execute(
        args.stage,
        args.mode,
        args.root,
        args.inventory,
        args.choices,
        args.workers,
        args.reserve_gb,
        args.output_reserve_gb,
    )


if __name__ == "__main__":
    main()
