"""Optimize whole rims on the training settings. Do not read any signed test responses."""

import argparse
from pathlib import Path

from nanollm.workshop import fixed_rim as design


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=design.tables.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    design.a.m.f.budget(design.PICKS.parent, args.reserve_gb, design.CAP + 1_000_000)
    doc = design.build(args.archive, args.verify)
    print(doc["signed_checks"], doc["proof"])


if __name__ == "__main__":
    main()
