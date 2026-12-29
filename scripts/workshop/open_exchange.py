"""Screen all chains. Use an empty working directory and repeat in reverse order."""

import argparse
from pathlib import Path

from nanollm.workshop import chain_pairs as pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "repeat", "check"))
    p.add_argument("--root", type=Path, default=Path("runs/open-exchange/geometry"))
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    p.add_argument("--reserve-gb", type=float, default=1)
    p.add_argument("--output-reserve-gb", type=float, default=1)
    a = p.parse_args()
    pairs.run(a.root, a.mode, a.workers, a.reserve_gb, a.output_reserve_gb)


if __name__ == "__main__":
    main()
