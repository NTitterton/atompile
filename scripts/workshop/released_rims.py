"""Release eighteen loaded followers and compare stationary states."""

import argparse
from pathlib import Path

from nanollm.workshop import released_rims as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seats", "measure", "repeat", "pack", "verify", "check"))
    p.add_argument("--held", type=Path, default=Path("artifacts/experiments/held-shapes"))
    p.add_argument("--loaded", type=Path, default=Path("artifacts/experiments/loaded-mesh"))
    p.add_argument("--root", type=Path, default=study.DEFAULT)
    p.add_argument("--library", type=Path)
    study.run(p.parse_args())


if __name__ == "__main__":
    main()
