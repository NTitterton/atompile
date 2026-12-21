"""Fit and test the whole-program library with the existing 120B prefix cache."""

import argparse
from pathlib import Path

from nanollm.library import fit, physical
from nanollm.posttrain.continuation import Plan, options
from nanollm.synthesis import space

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument(
        "mode", choices=["preflight", "inputs", "fit", "lock", "predict", "test", "verify"]
    )
    p.add_argument("--root", type=Path, default=physical.ROOT)
    p.add_argument("--base", type=Path, default=physical.BASE)
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-library"))
    p.add_argument(
        "--export", type=Path, help="Write joint AtomPile tables after test verification"
    )
    p.add_argument("--report", type=Path, default=Path("reports/library.json"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reserve-gb", type=int, default=700)
    args = p.parse_args()
    if not 1 <= args.workers <= 18 or args.reserve_gb < 0:
        p.error("Use 1 to 18 workers and a nonnegative reserve")
    if args.export and args.mode != "verify":
        p.error("Export with verify after a complete test run")
    plan = Plan.make(args)
    if args.mode == "preflight":
        parent, origin, rows, datasets = fit.lineage(
            plan, args.base, physical.read(physical.PREVIOUS), space.Domain()
        )
        print("Previous selection", parent["recommended"], origin)
        print(
            "Cached prefixes",
            {k: len(v) for k, v in rows.items()},
            sum(len(d.batches) for d in datasets),
        )
        raise SystemExit(0)
    study = fit.Training.open(
        plan, args.root, args.base, device="cuda" if args.mode == "fit" else "cpu"
    )
    if args.mode == "fit":
        lock = study.fit(plan)
    elif args.mode == "inputs":
        print("Fitting tables verified", study.keys)
        raise SystemExit(0)
    else:
        lock = study.lock(create=args.mode == "lock")
    print("Library selection", lock["recommended"], lock["alternatives"], flush=True)
    if args.mode == "predict":
        from nanollm.library.forecast import predict

        predict(plan, study, lock, args)
    if args.mode in ("test", "verify"):
        from nanollm.library.testset import evaluate

        report = evaluate(study, lock, args, create=args.mode == "test")
        if args.export:
            from atompile.library import build

            build(study, report, args.adapter, args.export)
