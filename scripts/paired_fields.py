"""Prepare an optional private research pack using the MP Open Data service."""

import argparse
from pathlib import Path

from atompile.paired import ROOT, collect, freeze


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    cmd = p.add_subparsers(dest="action", required=True)
    ls = cmd.add_parser("lock")
    ls.add_argument("--listing", type=Path, default=ROOT / "listing")
    get = cmd.add_parser("fetch")
    get.add_argument("--start", type=int, default=0)
    get.add_argument("--count", type=int, required=True)
    get.add_argument("--jobs", type=int, default=2)
    get.add_argument("--max-gb", type=float, required=True)
    get.add_argument("--reserve-gb", type=float, required=True)
    build = cmd.add_parser("build")
    build.add_argument("--start", type=int, default=0)
    build.add_argument("--count", type=int, required=True)
    build.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    lock = args.root / "paired.json.gz"
    if args.action == "lock":
        freeze(args.listing, lock)
    elif args.action == "build":
        from atompile.field_probes import convert

        convert(lock, args.start, args.count, args.workers)
    else:
        collect(
            lock,
            args.root / "raw",
            args.start,
            args.count,
            jobs=args.jobs,
            max_gb=args.max_gb,
            reserve_gb=args.reserve_gb,
        )


if __name__ == "__main__":
    main()
