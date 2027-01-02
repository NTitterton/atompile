"""Choose new drawings before inference and inventory all shuffled tokens."""

import argparse
from pathlib import Path

from nanollm.workshop import shuffled_cuts as inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("draw", "redraw", "tokens", "rebuild"))
    p.add_argument("--plan")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.phase in ("draw", "redraw"):
        if a.plan is not None or a.checkpoints is not None:
            p.error("Drawings do not use model inputs")
        inputs.draw(a.phase == "redraw", a.reserve_gb)
    else:
        if not a.plan or not a.checkpoints:
            p.error("Use --plan and --checkpoints to verify the shuffled prompts")
        inputs.record(a.plan, a.checkpoints, a.phase == "rebuild", a.reserve_gb)


if __name__ == "__main__":
    main()
