"""Fit, publish decisions and evaluate the two-player Shims game."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import shim_audit as audit
from nanollm.workshop import shim_fit as fit
from nanollm.workshop import shim_match as match
from nanollm.workshop import shim_prefix as prefix
from nanollm.workshop import shims


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "predict", "commit", "measure"])
    p.add_argument("--cache", type=Path, help="Verified prefix directory for the matching panel")
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--choices", help="SHA-256 of the published answers, required for scoring")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    stage = args.stage
    if bool(args.choices) != (stage == "measure"):
        p.error("Use --choices only for measurement")
    if stage == "predict" and args.verify:
        p.error("Use commit --verify to check predictions")
    gpu = stage in ("fit", "predict") and not args.verify
    if gpu and not args.cache:
        p.error("GPU fitting and inference require the corresponding --cache")
    root = shims.ROOT
    if gpu:
        call = fit.train if stage == "fit" else fit.predict
        call(root, args.cache, args.checkpoints, guard=args.guard_service, reserve=args.reserve_gb)
        if stage == "predict":
            print("Computed both sets of test scores")
            return
    if stage == "fit":
        file = prefix.POLICY
        result = audit.report(root / "models", fit.measurements(root), args.checkpoints)
    elif stage == "commit":
        file = shims.SEAL
        result = audit.commit(root / "predict", fit.measurements(root), args.checkpoints)
    else:
        file = shims.REPORT
        result = match.report(root, args.choices)
    league.ensure(file, result, verify=args.verify)
    print(file, digest(file))


if __name__ == "__main__":
    main()
