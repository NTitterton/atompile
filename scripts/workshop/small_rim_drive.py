"""Measure, repeat and verify Small Rim motion in separate processes."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import small_rim_drive as m


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=[*m.STAGES, "pack", "verify", "check"])
    p.add_argument("--plan", required=True)
    p.add_argument("--root", type=Path, default=m.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    a = p.parse_args()
    if a.phase in m.STAGES:
        m.run(a.plan, a.root, a.phase, a.reserve_gb, a.workers)
    else:
        m.archive(a.plan, a.root, a.output_reserve_gb, a.phase)


if __name__ == "__main__":
    main()
