"""Prepare drawings and collect the same training games with finer integration."""

import argparse
from pathlib import Path

from nanollm.workshop import reward_steps as tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "plan",
            "confirm",
            "questions",
            "validate",
            "control",
            *tool.PHASES,
            "record",
            "verify",
            "check",
        ),
    )
    parser.add_argument("--practice")
    parser.add_argument("--eight")
    parser.add_argument("--sha256")
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--root", type=Path, default=Path("runs/reward-steps"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--reserve-gb", type=float, default=15.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if (
        (a.phase in ("questions", "validate")) != (a.eight is not None)
        or (a.phase == "check") != (a.sha256 is not None)
        or (a.phase in (*tool.PHASES, "record", "verify", "check")) != (a.practice is not None)
        or (a.phase not in tool.PHASES and a.limit)
    ):
        parser.error(
            "Use --eight for questions and validate. Use --practice for measurement and scoring. Only check needs --sha256."
        )
    if a.phase == "control":
        tool.calibration(a.fields, a.workers)
    elif a.phase in ("plan", "confirm", "questions", "validate"):
        tool.prepare(a.eight, a.phase in ("confirm", "validate"), a.output_reserve_gb)
    elif a.phase in tool.PHASES:
        tool.launch(a.phase, a.practice, a.root, a.fields, a.workers, a.reserve_gb, a.limit)
    else:
        tool.pack(a.phase, a.practice, a.root, a.output_reserve_gb, a.sha256)


if __name__ == "__main__":
    main()
