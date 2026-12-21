"""Check every locked tooth design at 5 and 2.5 fs, then over ten cycles at 5 fs."""

import argparse
from pathlib import Path

from atompile.tooth import read
from nanollm.gears.endurance import compute

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/tooth"))
    p.add_argument("--config", type=Path, default=Path("configs/endurance.json"))
    p.add_argument("--output", type=Path, default=Path("runs/endurance"))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    compute(args.root, read(args.config), args.output, args.workers)
