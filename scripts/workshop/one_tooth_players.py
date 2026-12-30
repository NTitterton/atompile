"""Submit both one-tooth decoders twice and require matching hidden-state digests and raw logits."""

import argparse
from pathlib import Path

from nanollm.workshop import one_tooth_players as t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("predict", "record", "verify"):
        mode.add_argument("--" + key, action="store_true")
    parser.add_argument("--fits", nargs=2, required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--models", nargs=2, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--checkpoints", type=Path, default=t.p.backbone.CHECKPOINTS)
    args = parser.parse_args()
    if args.predict:
        if not args.models or args.repeat:
            parser.error("Specify --models and --output for one fresh prediction")
        t.predict(
            args.models,
            args.output,
            args.checkpoints,
            args.fits,
            args.observations,
            reserve=args.reserve_gb,
            guard=args.guard_service,
        )
        return
    if not args.repeat or args.models or args.guard_service:
        parser.error("Use --output and --repeat with the two completed predictions")
    t.p.cache.budget(t.PICKS.parent, args.reserve_gb, 26_000_000)
    print(
        t.record(
            (args.output, args.repeat), args.checkpoints, args.fits, args.observations, args.verify
        )
    )


if __name__ == "__main__":
    main()
