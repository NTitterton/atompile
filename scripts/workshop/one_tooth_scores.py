"""Score both One Tooth layouts. An offline check needs only the released files."""

import argparse
from pathlib import Path

from nanollm.workshop import one_tooth_measure as score


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    for key in ("record", "verify", "check"):
        group.add_argument("--" + key, action="store_true")
    cli.add_argument("--choices", required=True)
    cli.add_argument("--observations", required=True)
    cli.add_argument("--related", nargs=2, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--reserve-gb", type=float, default=10.0)
    args = cli.parse_args()
    if bool(args.root) == args.check:
        cli.error("Supply --root for --record or --verify only")
    print(
        score.grade(
            args.choices,
            args.observations,
            args.related,
            args.root,
            not args.record,
            args.reserve_gb,
        )
    )


if __name__ == "__main__":
    main()
