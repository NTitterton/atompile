"""Run or check the preregistered matched load sequences."""

import argparse
from pathlib import Path

from nanollm.gears import duty_trials as study

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--examples", type=Path, default=study.PORTABLE)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    study.run(a.root, a.examples, a.arms, a.workers, a.verify)
