"""Replay both limits and all five settings for the registered finalists."""

import argparse
from pathlib import Path

from nanollm.workshop import brake_finals as direct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*direct.PHASES, "record", "verify", "check"))
    parser.add_argument("--finalists", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--root", type=Path, default=Path("runs/brake-finals"))
    parser.add_argument("--reserve-gb", type=float, default=15.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if a.phase in direct.PHASES:
        direct.run(a.phase, a.finalists, a.root, a.workers, a.reserve_gb)
    else:
        direct.archive(a.phase, a.finalists, a.root, a.output_reserve_gb)


if __name__ == "__main__":
    main()
