"""Evaluate a fixed five-proposal filter on disjoint complete-cycle requests."""

import argparse

from nanollm.gears.tournament import fingerprint
from nanollm.revision import nominal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["inputs", "screen", "challenge", "report", "verify", "check"]
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--export", action="store_true", help="Export the checked result to AtomPile"
    )
    args = parser.parse_args()
    if args.workers < 1 or (args.export and args.stage != "verify"):
        parser.error("Use positive workers and export only during verification")
    if args.stage == "check":
        from atompile import cycle_filter

        print("Verified", cycle_filter.check()["report.json"])
        return
    plan = nominal.prepare()
    moves = sum(len({a["move"] for a in r["selected"].values()}) for r in plan["requests"])
    print(len(plan["requests"]), "requests", moves, "mounts", fingerprint(plan), flush=True)
    if args.stage == "inputs":
        return
    measured = nominal.evaluate(plan, nominal.ROOT, args.stage, args.workers)
    if args.stage in ("report", "verify"):
        from atompile import cycle_filter

        result = cycle_filter.finish(
            plan, *measured, verify=args.stage == "verify", export=args.export
        )
        print(result["primary"])


if __name__ == "__main__":
    main()
