"""Lock, score and audit the crossed chain-description grid."""

import argparse
from pathlib import Path

from nanollm.workshop import site_preference as probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("tokens", "confirm", "first", "repeat", "record", "verify", "check")
    )
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--reserve-gb", type=float, default=12)
    args = parser.parse_args()
    if args.phase in ("tokens", "confirm"):
        if not args.checkpoints:
            parser.error("Need the exact GPT-OSS tokenizer")
        probe.make(args.checkpoints, args.phase == "confirm", args.reserve_gb)
        return
    if not args.plan or args.phase != "check" and not args.root:
        parser.error("Need published --plan and, except for check, --root")
    if args.phase in probe.p.STAGES:
        if not args.models or not args.checkpoints:
            parser.error("Need --models and --checkpoints")
        probe.predict(
            args.plan, args.phase, args.checkpoints, args.models, args.root, args.reserve_gb
        )
    else:
        probe.record(args.plan, args.root, args.phase, args.reserve_gb)


if __name__ == "__main__":
    main()
