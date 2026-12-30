"""Train and audit limited corrections to the frozen physical estimate."""

import argparse
from pathlib import Path

from nanollm.workshop import bounded_fit as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "record", "verify"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--previous", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoints", type=Path, default=run.backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if (a.mode == "fit") != bool(a.cache and a.previous) or bool(a.cache) != bool(a.previous):
        p.error("Only the optimizer reads the training activations")
    data = run.inputs(a.checkpoints, a.root)
    if a.mode == "fit":
        run.train(a.output, data, a.cache, a.checkpoints, a.previous, reserve=a.reserve_gb)
        return
    with run.league.lock(a.output, verify=True):
        report = run.report(a.output, data)
    if a.mode == "record":
        run.cache.budget(run.FIT.parent, a.reserve_gb, 4_000_000)
    run.league.ensure(run.FIT, report, verify=a.mode == "verify")
    print("Bounded Chains", run.digest(run.FIT), flush=True)


if __name__ == "__main__":
    main()
