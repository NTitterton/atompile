"""Test the two Cold Ring submissions using direct contacts at each integration step."""

import argparse
from pathlib import Path

from nanollm.workshop import ring_finals as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*run.m.PHASES, "record", "verify", "check"))
    p.add_argument("--selection", required=True, help="SHA-256 of the committed proposals")
    p.add_argument("--root", type=Path, default=Path("runs/cold-ring-direct"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.stage in run.m.PHASES:
        run.run(a.stage, a.root, a.selection, a.workers, a.reserve_gb)
    else:
        run.archive(a.stage, a.root, a.selection, a.output_reserve_gb)


if __name__ == "__main__":
    main()
