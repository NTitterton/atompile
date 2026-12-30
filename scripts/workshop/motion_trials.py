"""Integrate the six published gear proposals twice and compare starts under load."""

import argparse
from pathlib import Path

from nanollm.workshop import motion_trials as trials


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=(*trials.PHASES, "record", "verify", "check"))
    cli.add_argument("--proposals", required=True, help="SHA-256 of the published selection report")
    cli.add_argument("--root", type=Path, default=Path("runs/motion-trials"))
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=2)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int, default=192)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    a = cli.parse_args()
    if a.phase in trials.PHASES:
        trials.run(a.phase, a.root, a.proposals, a.workers, a.reserve_gb, a.start, a.end)
    else:
        if (a.start, a.end) != (0, 192):
            cli.error("Recording and verification require the full set")
        trials.archive(a.phase, a.root, a.proposals, a.output_reserve_gb)


if __name__ == "__main__":
    main()
