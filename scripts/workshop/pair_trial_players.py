"""Make or verify the decisions for the withheld one-trial costs."""

import argparse
from pathlib import Path

from nanollm.workshop import pair_trial_players as m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ("play", "record", "verify"):
        group.add_argument("--" + key, action="store_true")
    parser.add_argument("--fit", required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for field in ("repeat", "labels", "models"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.play:
        if not args.models or args.labels or args.repeat:
            parser.error("Provide --models only for play")
        m.predict(
            args.models,
            args.output,
            args.checkpoints,
            args.fit,
            reserve=args.reserve_gb,
            guard=args.guard_service,
        )
        return
    if args.models or not args.repeat or not args.labels:
        parser.error("Both predictions and --labels needed")
    m.p.cache.budget(m.PICKS.parent, args.reserve_gb, 25_000_000)
    pin = m.record([args.output, args.repeat], args.checkpoints, args.fit, args.labels, args.verify)
    m.locked(pin, args.labels)
    print(m.PICKS, pin, flush=True)


if __name__ == "__main__":
    main()
