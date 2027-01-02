"""Validate, train or replay finer-reward designer and inspector adapters."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import reward_fit as trainer
from nanollm.workshop.indexed_fields import write_once


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("preflight", "train", "record", "verify"))
    p.add_argument("--fields", required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--guard", action="store_true")
    args = p.parse_args()
    context = trainer.manifest(args.fields, args.parent, args.checkpoints)
    if args.phase == "preflight":
        trainer.check_prompts(context[0], *context[2:5])
        print(
            "parents",
            len(trainer.p.SEEDS),
            "branches",
            len(trainer.r.LAYERS),
            "per branch",
            trainer.a.UPDATES,
            "examples",
            trainer.a.TRACES,
        )
        return
    if args.phase == "train":
        trainer.start(
            args.parent, args.output, context, args.checkpoints, args.reserve_gb, args.guard
        )
        return
    dest = trainer.a.FIT
    verify = args.phase == "verify"
    if (
        dest.is_symlink()
        or dest.exists() != verify
        or args.output.is_symlink()
        or args.parent.is_symlink()
        or args.output.resolve() == args.parent.resolve()
    ):
        p.error("Use separate parent and continuation directories and the appropriate report phase")
    with (
        trainer.league.lock(args.parent, verify=True),
        trainer.league.lock(args.output, verify=True),
    ):
        trainer.parents(args.parent, context[1])
        if any(item.is_symlink() for item in args.output.iterdir()):
            raise ValueError("Linked training file")
        report = trainer.validate(args.parent, args.output, context)
    data = trainer.r.d.encode(report)
    if len(data) > trainer.r.d.LIMIT:
        raise ValueError("Excessive report size")
    if not verify:
        trainer.run.cache.budget(dest.parent, args.reserve_gb, trainer.r.d.LIMIT)
    write_once(dest, data, verify)
    print(
        dest,
        digest(dest),
        report["adapters"],
        report["steps"],
        report["error"],
        report["gradient_error"],
    )


if __name__ == "__main__":
    main()
