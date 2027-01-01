"""Freeze action choices and challenges before screening either evaluation panel."""

import argparse
from pathlib import Path

from nanollm.workshop import brake_players as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "repeat", "record", "verify", "check"))
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--fit")
    parser.add_argument("--picks")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args()
    if args.phase == "check":
        if not args.picks:
            parser.error("Specify --picks to reproduce probabilities from the recorded logits")
        study.check(args.tasks, args.picks)
        return
    if not (args.fit and args.output and args.checkpoints):
        parser.error("Provide the observed inputs, fit and run directories")
    settings = study.inputs(args.tasks, args.fit)
    if args.phase in ("predict", "repeat"):
        if args.models is None:
            parser.error("Provide --models for live predictions")
        study.predict(
            args.output,
            args.models,
            args.checkpoints,
            settings,
            reverse=args.phase == "repeat",
            reserve=args.reserve_gb,
            guard=args.guard,
        )
    else:
        study.record(
            args.output,
            args.checkpoints,
            settings,
            verify=args.phase == "verify",
            reserve=args.reserve_gb,
        )


if __name__ == "__main__":
    main()
