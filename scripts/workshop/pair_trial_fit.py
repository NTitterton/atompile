"""Run the one-trial experiment and replay all its training objectives."""

import argparse
from pathlib import Path

from nanollm.workshop import pair_trial_audit as audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ("fit", "record", "verify"):
        group.add_argument("--" + key, action="store_true")
    for field in ("labels", "checkpoints", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.fit != bool(args.cache):
        parser.error("--cache required with --fit only")
    f = audit.f
    prepared = f.inputs(args.labels, args.training, args.tokens, args.checkpoints)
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
    with f.r.league.lock(args.output, verify=True):
        info = audit.report(args.output, prepared)
    f.r.cache.budget(f.REPORT.parent, args.reserve_gb, 2_000_000)
    f.r.league.ensure(f.REPORT, info, verify=args.verify)
    print(f.REPORT, f.digest(f.REPORT), flush=True)


if __name__ == "__main__":
    main()
