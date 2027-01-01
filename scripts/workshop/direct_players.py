"""Run the registered nine tasks without passing outcome tables to any player."""

import argparse
from pathlib import Path

from nanollm.workshop import direct_players as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=run.d.MODELS)
    p.add_argument("action", choices=("inputs", "first", "repeat", "record", "verify", "check"))
    p.add_argument("--checkpoints", type=Path, default=run.backbone.CHECKPOINTS)
    p.add_argument("--models", type=Path, default=Path("artifacts/experiments"))
    p.add_argument("--preserve", type=Path, default=Path("artifacts/experiments/preserve-players"))
    p.add_argument("--archive", type=Path, default=Path("artifacts/experiments/event-prompts"))
    p.add_argument("--root", type=Path)
    p.add_argument("--count", type=int, help="Stop after this many newly completed blocks")
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--sha256")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", help="Verified support training receipt for GPT-OSS")
    group.add_argument("--proof", help="Verified compact model receipt for Inkling")
    args = p.parse_args()
    if bool(args.fit) != (args.model == "gpt-oss"):
        p.error("Use --fit for GPT-OSS or --proof for Inkling")
    if (args.action == "check") != (args.sha256 is not None):
        p.error("Use --sha256 for check")
    if args.action not in ("check", "inputs") and args.root is None:
        p.error("Supply --root to run or replay predictions")
    if args.count is not None and (args.count < 1 or args.action not in ("first", "repeat")):
        p.error("Use a positive block count for inference")
    job = run.cpu.plan(args.model, args.fit, args.proof)
    if args.action in ("inputs", "first", "repeat"):
        run.play(args, job)
    else:
        run.finish(args, job)


if __name__ == "__main__":
    main()
