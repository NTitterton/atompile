"""Run or replay all sixteen initial tooth pairs for all submitted motion designs."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import tooth_motion as m


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=[*m.PHASES, "pack", "verify", "check"])
    p.add_argument("--root", type=Path, default=m.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--workers", type=int, choices=range(1, 15), default=1)
    a = p.parse_args()
    if a.phase in m.PHASES:
        m.run(a.phase, a.root, a.workers, a.reserve_gb)
    else:
        m.archive(a.phase, a.root, a.reserve_gb)


if __name__ == "__main__":
    main()
