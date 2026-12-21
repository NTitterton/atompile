"""Train and assess a separate language-model adapter for joint atom selection."""

import argparse
from pathlib import Path

from nanollm.posttrain.continuation import Plan, options
from nanollm.synthesis import fit, select, teachers

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("mode", choices=["cache", "fit", "lock", "cache-test", "test"])
    p.add_argument("--study", type=Path, default=Path("runs/synthesis"))
    p.add_argument("--assembly-config", type=Path, default=Path("configs/synthesis.json"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-assembly"))
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--reserve-gb", type=int, default=900)
    args = p.parse_args()
    cfg = teachers.load(args.assembly_config)
    root = args.study
    plan = Plan.make(args)
    if args.mode == "lock":
        print(select.verify(root, cfg, create=True))
    elif args.mode == "fit":
        fit.fit(plan, root, cfg, args.workers)
    elif args.mode == "test":
        from nanollm.synthesis.final import evaluate

        evaluate(plan, root, cfg, args.workers, args.adapter)
    else:
        fit.cache(plan, root, cfg, test=args.mode == "cache-test", reserve_gb=args.reserve_gb)
