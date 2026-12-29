"""Check the most sensitive local cut at the selected peaks and nearby angles."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import tooth_change as q


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=q.SUMMARY)
    p.add_argument("--readings", type=Path, default=q.RECORDS)
    p.add_argument("--reserve-gb", type=float, default=10)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    op.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        q.run(args)
    q.audit.verify(args.out, args.readings)


if __name__ == "__main__":
    main()
