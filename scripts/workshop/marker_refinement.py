"""Simulate only preselected wheels and replay the paired test of marker attention."""

import argparse
from pathlib import Path

from nanollm.workshop import marker_refinement as procedure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("plan", "confirm", *procedure.PHASES, "record", "verify", "check")
    )
    p.add_argument("--plan")
    p.add_argument("--sha256")
    p.add_argument("--root", type=Path, default=Path("runs/marker-refinement"))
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
    if (a.phase in ("plan", "confirm")) != (a.plan is None):
        p.error("Use --plan only with the frozen list")
    if a.phase in ("plan", "confirm"):
        procedure.file_plan(a.phase == "confirm", a.output_reserve_gb)
    elif a.phase in procedure.PHASES:
        procedure.launch(a.phase, a.plan, a.root, a.fields, a.workers, a.reserve_gb, a.limit)
    else:
        procedure.collect(a.phase, a.plan, a.root, a.output_reserve_gb, a.sha256)


if __name__ == "__main__":
    main()
