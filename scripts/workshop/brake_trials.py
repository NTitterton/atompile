"""Fix all patterns before screening. Require the vote receipt for both evaluation panels."""

import argparse
from pathlib import Path

from nanollm.workshop import brake_trials as t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("design", *t.d.PANELS))
    parser.add_argument(
        "phase", choices=("draw", "validate", *t.PHASES, "record", "verify", "check")
    )
    parser.add_argument("--control")
    parser.add_argument("--previous")
    parser.add_argument("--design")
    parser.add_argument("--vote")
    parser.add_argument("--root", type=Path, default=Path("runs/five-brakes"))
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--count", type=int, default=0, help="Maximum new blocks in this run, zero for all"
    )
    parser.add_argument("--reserve-gb", type=float, default=15.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if a.split == "design":
        if (
            a.phase not in ("draw", "validate")
            or not a.control
            or not a.previous
            or a.count
            or a.design
            or a.vote
        ):
            parser.error(
                "Use draw or validate with the six-wheel control and Cold Ring screen digests"
            )
        t.draw(a.control, a.previous, a.phase == "validate", a.output_reserve_gb)
        return
    if (
        a.phase in ("draw", "validate")
        or not a.design
        or a.control
        or a.previous
        or bool(a.vote) != (a.split != "train")
        or a.count
        and a.phase not in t.PHASES
    ):
        parser.error("Supply the design digest and the vote digest for evaluation panels only")
    if a.phase in t.PHASES:
        t.measure(
            a.split, a.phase, a.design, a.vote, a.root, a.fields, a.workers, a.reserve_gb, a.count
        )
    else:
        t.archive(a.split, a.phase, a.design, a.vote, a.root, a.output_reserve_gb)


if __name__ == "__main__":
    main()
