"""Lock the four players' answers, rerun each wheel and compare resolutions after the test."""

import argparse
from pathlib import Path

from nanollm.workshop import fine_cuts as tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("select", "confirm", *tool.PHASES, "record", "verify", "check")
    )
    parser.add_argument("--tasks")
    parser.add_argument("--votes")
    parser.add_argument("--choices")
    parser.add_argument("--test")
    parser.add_argument("--sha256")
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--root", type=Path, default=Path("runs/fine-cuts"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reserve-gb", type=float, default=15.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if a.phase in ("select", "confirm"):
        if not a.tasks or not a.votes or a.choices or a.test or a.sha256:
            parser.error("Select with --tasks and --votes before reading measurements")
        tool.select(a.tasks, a.votes, a.phase == "confirm", a.output_reserve_gb)
    elif not a.choices or a.tasks or a.votes:
        parser.error("Use --choices for the locked answer list")
    elif a.phase in tool.PHASES:
        if a.test or a.sha256:
            parser.error("Measure without test scores")
        tool.run(a.phase, a.choices, a.root, a.fields, a.workers, a.reserve_gb)
    else:
        if not a.test or bool(a.sha256) != (a.phase == "check"):
            parser.error("Grade with --test and supply --sha256 only for check")
        tool.archive(a.phase, a.choices, a.test, a.root, a.output_reserve_gb, a.sha256)


if __name__ == "__main__":
    main()
