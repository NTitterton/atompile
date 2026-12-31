"""Replay all distinct neighbor proposals at both finer step limits with the full contact field."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import neighbor_steps as r


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("measure", "repeat", "record", "verify", "check"))
    cli.add_argument("--picks", required=True)
    cli.add_argument("--grade")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--fields", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    cli.add_argument("--reserve-gb", type=float, default=10)
    a = cli.parse_args()
    if a.phase != "check" and not a.root:
        cli.error("Give --root for replays")
    if a.phase in ("measure", "repeat"):
        if not a.fields or a.grade:
            cli.error("Use fields without earlier test results for measurement")
        r.measure(a.root, a.fields, a.picks, a.phase, a.workers, a.reserve_gb)
    else:
        if not a.grade or a.fields:
            cli.error("Compare against the earlier measured score")
        r.archive(a.phase, a.picks, a.grade, a.root, a.reserve_gb)


if __name__ == "__main__":
    main()
