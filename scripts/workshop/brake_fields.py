"""Reproduce the multi-load launch estimates on the original six comparison gears."""

import argparse
from pathlib import Path

from nanollm.workshop import brake_fields as field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify", "check"))
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    field.run(args.fields, args.phase, args.reserve_gb)


if __name__ == "__main__":
    main()
