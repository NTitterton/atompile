"""Fit independent chain players or independently replay their logged objectives."""

import argparse
from pathlib import Path

from nanollm.workshop import single_audit as audit

run = audit.run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "record", "verify"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoints", type=Path, default=run.backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if (a.mode == "fit") != bool(a.cache):
        p.error("Only the optimizer reads the training activations")
    data = run.inputs(a.checkpoints, a.root, a.tokens)
    if a.mode == "fit":
        run.train(a.output, data, a.cache, a.checkpoints, reserve=a.reserve_gb)
        return
    with run.league.lock(a.output, verify=True):
        report = audit.report(a.output, data)
    if a.mode == "record":
        run.cache.budget(run.FIT.parent, a.reserve_gb, 4_000_000)
    run.league.ensure(run.FIT, report, verify=a.mode == "verify")
    print("Single Chains", run.digest(run.FIT), flush=True)


if __name__ == "__main__":
    main()
