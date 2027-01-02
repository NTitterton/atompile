"""Reload the same follower with two different preparation histories."""

import argparse
from pathlib import Path

from nanollm.workshop import reloaded_rims as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("plan", "confirm", "measure", "repeat", "pack", "verify", "check")
    )
    p.add_argument("--plan", help="SHA-256 of reports/reload-starts.json")
    p.add_argument("--root", type=Path, default=study.DEFAULT)
    p.add_argument("--held", type=Path, default=study.q.h.ROOT)
    p.add_argument("--released", type=Path, default=study.q.shapes.ROOT)
    p.add_argument("--reserve-bytes", type=int, default=128_000_000)
    p.add_argument("--library", type=Path)
    args = p.parse_args()
    if args.reserve_bytes < 0 or (
        args.stage not in ("plan", "check") and not study.d.fingerprint(args.plan)
    ):
        p.error("Use a nonnegative reserve and the exact plan digest after planning")
    study.run(args)


if __name__ == "__main__":
    main()
