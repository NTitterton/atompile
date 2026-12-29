"""Score all 480 Whole Pattern proposals and three hindsight policies."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import pattern_report as study


def main():
    p = ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--choices", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--check-sha", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    study.study(a.root, a.choices, a.test, a.check_sha, a.workers, a.reserve_gb, a.verify)


if __name__ == "__main__":
    main()
