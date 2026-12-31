"""Rank eligible rings by learned cut interactions and compare three equal budgets."""

import argparse
from pathlib import Path

from nanollm.workshop import cut_order as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("draw", "validate", *run.PHASES, "record", "verify", "check"))
    p.add_argument("--plan", help="SHA-256 of the committed drawing list")
    p.add_argument("--root", type=Path, default=Path("runs/cut-order"))
    p.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.step in ("draw", "validate"):
        if a.plan:
            p.error("No drawing list needed")
        run.plan(a.step == "validate")
    elif not a.plan:
        p.error("Supply the published drawing digest with --plan")
    elif a.step in run.PHASES:
        run.measure(a.step, a.root, a.plan, a.fields, a.workers, a.reserve_gb)
    else:
        run.archive(a.step, a.plan, a.root, a.output_reserve_gb)


if __name__ == "__main__":
    main()
