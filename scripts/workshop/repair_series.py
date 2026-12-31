"""Run the next launch screen only after publishing all the choices for this round."""

import argparse
from pathlib import Path

from nanollm.workshop import repair_series as t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("draw", "validate", *t.g.PHASES, "record", "verify", "check"))
    p.add_argument("--turn", type=int, choices=t.x.STAGES)
    p.add_argument("--plan")
    p.add_argument("--commit", help="The plan at turn zero, otherwise this turn's choice receipt")
    p.add_argument("--root", type=Path, default=Path("runs/three-repairs"))
    p.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.phase in ("draw", "validate"):
        if a.plan or a.commit or a.turn is not None:
            p.error("No previous round at draw time")
        t.prepare(a.phase == "validate")
    else:
        if not a.plan or not a.commit or a.turn is None:
            p.error("Need the plan SHA-256, turn and relevant proposal SHA-256")
        if a.phase in t.g.PHASES:
            t.run(a)
        else:
            t.archive(a)


if __name__ == "__main__":
    main()
