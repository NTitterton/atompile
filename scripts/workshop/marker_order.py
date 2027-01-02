"""Test whether cut selection follows a physical choice as the markers move."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import marker_order as job


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("tokens", "rebuild", "predict", "repeat", "record", "verify", "check")
    )
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--tokens")
    p.add_argument("--sha256")
    p.add_argument("--models", type=Path, default=Path("runs/brake-players"))
    p.add_argument("--output", type=Path, default=Path("runs/marker-order"))
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--guard", action="store_true")
    args = p.parse_args()
    if (args.phase == "check") != (args.sha256 is not None) or (
        args.phase not in ("check", "tokens", "rebuild")
    ) != (args.tokens is not None):
        p.error(
            "Use --sha256 with check only and --tokens with the registered prediction and record phases"
        )
    s = job.study
    if args.phase == "check":
        print(s.locked(args.sha256)["readouts"])
        return
    if not args.checkpoints:
        p.error("Supply --checkpoints with the original tokenizer and model")
    if args.phase in ("tokens", "rebuild"):
        return job.tokens(args.checkpoints, args.phase == "rebuild", args.reserve_gb)
    context = job.setup(args.checkpoints, args.models, args.tokens)
    if args.phase in ("predict", "repeat"):
        return job.engine.predict(
            args.output,
            [args.models],
            args.checkpoints,
            context,
            reverse=args.phase == "repeat",
            reserve=args.reserve_gb,
            guard=args.guard,
        )
    job.engine.record(
        args.output, context, s.REPORT, s.RAW, s.receipt, args.phase == "verify", args.reserve_gb
    )
    print(s.REPORT, digest(s.REPORT), flush=True)


if __name__ == "__main__":
    main()
