"""Run the engineering search independently of the learned entry."""

import argparse
from pathlib import Path

from nanollm.workshop import brake_transfer as t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("select", "confirm", *t.PHASES, "record", "verify", "check")
    )
    parser.add_argument("--votes")
    parser.add_argument("--rims")
    parser.add_argument("--selection")
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--root", type=Path, default=Path("runs/brake-refined"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reserve-gb", type=float, default=15.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if a.phase in ("select", "confirm"):
        if a.selection or not a.votes or not a.rims:
            parser.error("Select with --votes and --rims")
        t.select(a.votes, a.rims, a.phase == "confirm", a.output_reserve_gb)
    elif not a.selection or a.votes or a.rims:
        parser.error("Refine with --selection only")
    elif a.phase in t.PHASES:
        t.run(a.phase, a.selection, a.root, a.fields, a.workers, a.reserve_gb)
    else:
        t.archive(a.phase, a.selection, a.root, a.output_reserve_gb)


if __name__ == "__main__":
    main()
