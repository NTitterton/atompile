"""Train and check the one-condition continuation on the original cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from nanollm.workshop import one_challenge as run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "record", "verify"))
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--checkpoints", type=Path, default=run.r.backbone.CHECKPOINTS)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    args = cli.parse_args()
    if (args.phase == "fit") != bool(args.cache):
        cli.error("Use --cache only for training")
    study = run.inputs(args.checkpoints)
    if args.phase == "fit":
        run.train(args, study)
    else:
        out = run.rules.FIT
        verify = args.phase == "verify"
        if out.is_symlink() or out.exists() != verify:
            cli.error("Write once to an empty output, then verify")
        doc = run.report(args, study)
        run.league.ensure(out, doc, verify=verify)
        print(out, run.digest(out), flush=True)


if __name__ == "__main__":
    main()
