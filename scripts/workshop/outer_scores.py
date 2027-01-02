"""Measure the additional wheels and compare the six matched teams with three controls."""

import argparse
from pathlib import Path

from nanollm.workshop import outer_scores as procedure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("plan", "confirm", *procedure.PHASES, "record", "verify", "check")
    )
    p.add_argument("--choices")
    p.add_argument("--rewards")
    p.add_argument("--plan")
    p.add_argument("--reference")
    p.add_argument("--sha256")
    p.add_argument("--root", type=Path, default=Path("runs/outer-trials"))
    p.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reserve-gb", type=float, default=15.0)
    p.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = p.parse_args()
    if (a.phase == "check") != (a.sha256 is not None) or (
        a.limit and a.phase not in procedure.PHASES
    ):
        p.error("Use --sha256 with check only and --limit with a simulation traversal")
    if a.phase in ("plan", "confirm"):
        if not a.choices or not a.rewards or a.plan or a.reference:
            p.error("Register with --choices and --rewards before reading any outcomes")
        procedure.prepare(a.choices, a.rewards, a.phase == "confirm", a.output_reserve_gb)
        return
    if not a.plan or a.choices or a.rewards or bool(a.reference) == (a.phase in procedure.PHASES):
        p.error("Give --plan and add --reference only at grading")
    if a.phase in procedure.PHASES:
        procedure.launch(a.phase, a.plan, a.root, a.fields, a.workers, a.reserve_gb, a.limit)
    else:
        procedure.collect(a.phase, a.plan, a.reference, a.root, a.output_reserve_gb, a.sha256)


if __name__ == "__main__":
    main()
