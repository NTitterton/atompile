"""Verify the H16 diameter bound and commit the forty crossed pairs."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import small_rim as m


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=m.PLAN)
    p.add_argument("--reserve-gb", type=float, default=10)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = p.parse_args()
    doc = m.plan()
    if args.record:
        m.f.budget(args.plan.parent, args.reserve_gb, 5_000_000)
        with args.plan.open("x") as f:
            m.json.dump(doc, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    elif m.c.encode(doc) != m.c.encode(m.read(args.plan)):
        raise ValueError("Different lineup")
    print(doc["bound"], doc["pairs"], m.digest(args.plan), flush=True)


if __name__ == "__main__":
    main()
