"""Fit a separate history-dependent designer and compare equal-budget revisions."""

import argparse
from pathlib import Path

from nanollm.posttrain.continuation import Plan, options
from nanollm.revision import study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument(
        "mode", choices=("parents", "cache", "sft", "histories", "rl", "lock", "test", "verify")
    )
    p.add_argument("--reserve-gb", type=int, default=750)
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-revision"))
    args = p.parse_args()
    plan = Plan.make(args)
    if args.mode == "parents":
        study.rank_parents(plan)
    elif args.mode == "cache":
        study.cache(plan)
    elif args.mode == "histories":
        study.collect_league(plan)
    elif args.mode in ("rl", "sft"):
        study.fit(plan, args.mode)
    elif args.mode == "lock":
        print(study.lock(plan, create=True))
    else:
        from nanollm.revision import assess

        assess.run(plan, verify=args.mode == "verify")


if __name__ == "__main__":
    main()
