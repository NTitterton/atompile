"""Prepare and confirm the ordered starting wheels for Eight Moves."""

import argparse

from nanollm.workshop.eight_drawings import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["draw", "verify"])
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    args = parser.parse_args()
    prepare(args.phase == "verify", args.reserve_gb)


if __name__ == "__main__":
    main()
