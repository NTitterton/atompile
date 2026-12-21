"""Run the controlled, repeated tooth-editing tournament on the beam rotors."""

import argparse
from pathlib import Path

from nanollm.gears.tournament import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("training", "selection", "evaluation", "all"))
    p.add_argument("--config", type=Path, default=Path("configs/tooth.json"))
    p.add_argument("--root", type=Path, default=Path("runs/tooth"))
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args())
