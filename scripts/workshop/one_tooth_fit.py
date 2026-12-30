"""Measure, train and replay a single repair on GPT-OSS-120B."""

import argparse
from pathlib import Path

from nanollm.workshop import cache
from nanollm.workshop import one_tooth_inputs as data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["labels", *data.game.MODES])
    flags = parser.add_mutually_exclusive_group(required=True)
    for k in ("record", "verify", "fit"):
        flags.add_argument("--" + k, action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--training")
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.action == "labels":
        if not args.root or args.fit or args.cache or args.output or args.training:
            parser.error("Labels require --root and --record or --verify only")
        cache.budget(data.TRAIN.parent, args.reserve_gb, 14_000_000)
        results = data.labels(args.root, args.verify)
        data.b.sweep.record(data.TRAIN, results, args.verify)
        pin = data.digest(data.TRAIN)
        data.training(pin)
        print(data.TRAIN, pin, flush=True)
        return
    if (
        args.root
        or not args.training
        or not args.output
        or not args.checkpoints
        or bool(args.cache) != args.fit
    ):
        parser.error("Pass --training, --output, --checkpoints, and --cache with --fit only")
    from nanollm.workshop import one_tooth_audit as audit

    f = audit.f
    prepared = f.inputs(args.action, args.training, args.checkpoints)
    if args.fit:
        f.train(
            args.output,
            prepared,
            args.cache,
            args.checkpoints,
            guard=args.guard_service,
            reserve=args.reserve_gb,
        )
        return
    dest = f.REPORTS[args.action]
    cache.budget(dest.parent, args.reserve_gb, 2_000_000)
    with f.r.league.lock(args.output, verify=True):
        info = audit.report(args.output, prepared)
    f.r.league.ensure(dest, info, verify=args.verify)
    print(dest, data.digest(dest), flush=True)


if __name__ == "__main__":
    main()
