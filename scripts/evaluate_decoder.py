"""Lock one adapter from validation, then evaluate the locked candidates on final tests."""

import argparse
from pathlib import Path

from nanollm.posttrain.continuation import Plan, options
from nanollm.posttrain.holdout import evaluate, lock

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("mode", choices=("lock", "test"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm"))
    args = p.parse_args()
    plan = Plan.make(args)
    if args.mode == "lock":
        print(lock(plan, create=True))
    else:
        report = evaluate(plan, args.adapter)
        print(report["count"], report["selection"]["recommended"])
