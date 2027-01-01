"""Check a third grid for the leading wheels and two grids for time-step disputes."""

import argparse
from pathlib import Path

from nanollm.workshop import brake_steps as band


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("control", *band.m.PHASES, "record", "verify", "check"))
    p.add_argument("--reference", help="SHA-256 of the Brake Tolerance manifest")
    p.add_argument("--root", type=Path, default=Path("runs/brake-steps"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    a = p.parse_args()
    if not a.reference:
        p.error("Supply the Brake Tolerance archive digest")
    elif a.phase == "control":
        band.control(a.reference)
    elif a.phase in band.m.PHASES:
        band.run(a.phase, a.root, a.reference, a.workers, a.reserve_gb)
    else:
        band.archive(a.phase, a.root, a.reference, a.output_reserve_gb)


if __name__ == "__main__":
    main()
