"""Practice a paired edit on the opposite side of an indexed wheel."""

import argparse
from pathlib import Path

from nanollm.workshop import opposite_teeth as bench


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("control", "draw", "redraw", *bench.m.PHASES, "record", "verify", "check")
    )
    p.add_argument("--plan", help="SHA-256 of the selected designs")
    p.add_argument("--root", type=Path, default=Path("runs/opposite-teeth"))
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.phase == "control":
        bench.control()
    elif a.phase in ("draw", "redraw"):
        bench.draw(a.phase == "redraw", a.reserve_gb)
    elif not a.plan:
        p.error("Supply the plan digest")
    elif a.phase in bench.m.PHASES:
        bench.run(a.phase, a.root, a.plan, a.workers, a.reserve_gb)
    else:
        bench.archive(a.phase, a.root, a.plan, a.reserve_gb)


if __name__ == "__main__":
    main()
