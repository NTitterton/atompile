"""Replay GPT-OSS-120B on the bridge interactions in both orders."""

import argparse
from pathlib import Path

from nanollm.workshop import bridge_choices as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "repeat", "record", "verify", "check"))
    parser.add_argument("--study", required=True)
    parser.add_argument("--fit")
    parser.add_argument("--players")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args()
    if args.phase == "check":
        if not args.players:
            parser.error("Specify --players to verify model readouts against the fit")
        run.check(args.study, args.players)
        return
    if not (args.fit and args.output and args.checkpoints):
        parser.error("Provide the observed inputs, fit and run directories")
    settings = run.inputs(args.study, args.fit)
    if args.phase in ("predict", "repeat"):
        if args.models is None:
            parser.error("Provide --models for live predictions")
        run.predict(
            args.output,
            args.models,
            args.checkpoints,
            settings,
            reverse=args.phase == "repeat",
            reserve=args.reserve_gb,
            guard=args.guard,
        )
    else:
        run.record(
            args.output,
            args.checkpoints,
            settings,
            verify=args.phase == "verify",
            reserve=args.reserve_gb,
        )


if __name__ == "__main__":
    main()
