"""Check fixed drawings or the frozen feedback swaps using the Tooth Combinations tables."""

import argparse
from pathlib import Path

from nanollm.workshop import swap_scores as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=study.api.ROOT)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--choices", help="Digest of the published swaps")
    p.add_argument("--reserve-gb", type=float, default=10)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = p.parse_args()
    study.a.m.f.budget(study.BASE.parent, args.reserve_gb, 4_000_000)
    report = study.study(args.archive, args.choices, args.verify)
    print(report["priced"], report["cost_digest"])


if __name__ == "__main__":
    main()
