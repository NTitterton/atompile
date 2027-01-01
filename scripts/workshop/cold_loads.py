"""Test how many starts of the 120-start gear pass every brake."""

import argparse
from pathlib import Path

from nanollm.workshop import cold_loads as band


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("control", *band.m.PHASES, "record", "verify", "check"))
    p.add_argument("--nominal", help="SHA-256 of the saved nominal results")
    p.add_argument("--root", type=Path, default=Path("runs/cold-loads"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    a = p.parse_args()
    if not a.nominal:
        p.error("Supply the published results for the original brake")
    elif a.phase == "control":
        band.control(a.nominal)
    elif a.phase in band.m.PHASES:
        band.run(a.phase, a.root, a.nominal, a.workers, a.reserve_gb)
    else:
        band.archive(a.phase, a.root, a.nominal, a.output_reserve_gb)


if __name__ == "__main__":
    main()
