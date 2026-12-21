"""Fetch the original ANI-2x archive for an independent force comparison."""

import argparse
from pathlib import Path

from atompile import ani
from atompile.fetch import Budget, client, fetch, gigabytes

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fetch", "locate", "match"))
    p.add_argument("--cache", type=Path, default=Path(".local/research/ani"))
    p.add_argument("--reserve-gb", type=gigabytes)
    p.add_argument("--inventory", type=Path, default=Path("artifacts/inventory"))
    p.add_argument("--root", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--raw", type=Path, default=Path(".local/pile/raw"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/ani-reference"))
    args = p.parse_args()
    if args.mode == "fetch":
        if args.reserve_gb is None:
            p.error("Pass --reserve-gb to fetch")
        with client() as network:
            print(fetch(network, ani.OBJECT, args.cache, Budget(ani.OBJECT.size, args.reserve_gb)))
    elif args.mode == "locate":
        summary = ani.locate(args.inventory, args.root, args.raw, args.cache / "links")
        print(summary["names_per_structure"], len(summary["groups"]), "groups")
    elif args.mode == "match":
        from atompile import ani_reference

        if args.reserve_gb is None:
            p.error("Pass --reserve-gb to match")
        result = ani_reference.build(args.cache, args.root, args.dest, args.reserve_gb)
        print(result["summary"])
