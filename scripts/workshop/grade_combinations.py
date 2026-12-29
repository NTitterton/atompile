"""Reveal all combination grades after committing both sets of logits and decisions."""

import argparse
from pathlib import Path

from nanollm.workshop import combination_report as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    parser.add_argument("--choices", nargs=2, metavar=("PHYSICAL", "RANKED"), required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    study.grade(
        args.root,
        args.choices,
        args.observations,
        workers=args.workers,
        reserve=args.reserve_gb,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
