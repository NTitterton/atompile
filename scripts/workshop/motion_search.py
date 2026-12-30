"""Search for better paired starts within the reference mass and mounting."""

import argparse
from pathlib import Path

from nanollm.workshop import motion_search as search


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=(*search.PHASES, "record", "verify", "check"))
    cli.add_argument("--home", type=Path, default=Path("runs/motion-search"))
    cli.add_argument("--fields", type=Path, default=search.src.ROOT)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    cli.add_argument("--reserve-gb", type=float, default=10)
    a = cli.parse_args()
    if a.phase in search.PHASES:
        search.generate(a.home, a.fields, a.phase, a.workers, a.reserve_gb)
    else:
        search.pack(a.home, a.phase, a.reserve_gb)


if __name__ == "__main__":
    main()
