"""Reread the original gear options with the compact attention calculation."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import compact_choices as job


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("preflight", "predict", "repeat", "record", "verify", "check"))
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--fit")
    p.add_argument("--arithmetic", help="Digest of the passed Marker Arithmetic report")
    p.add_argument("--sha256")
    p.add_argument("--models", type=Path, default=Path("runs/separate-fit/players"))
    p.add_argument("--output", type=Path, default=Path("runs/compact-choices"))
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--guard", action="store_true")
    args = p.parse_args()
    if (args.phase == "check") != (args.sha256 is not None) or (args.phase != "check") != (
        args.fit is not None
    ):
        p.error(
            "Use --sha256 with check only and --fit with the registered prediction and record phases"
        )
    s = job.study
    if args.phase == "check":
        print(s.locked(args.sha256)["readouts"])
        return
    if not args.checkpoints:
        p.error("Supply --checkpoints with the original tokenizer and model")
    models = args.models
    if not args.arithmetic:
        p.error("Supply the published --arithmetic result digest")
    context = job.setup(args.checkpoints, models, args.fit, args.arithmetic)
    if args.phase == "preflight":
        print(len(context[1]), len(context[2]), s.READOUTS)
        return
    if args.phase in ("predict", "repeat"):
        return job.predict(
            args.output,
            [models],
            args.checkpoints,
            context,
            reverse=args.phase == "repeat",
            reserve=args.reserve_gb,
            guard=args.guard,
        )
    job.record(
        args.output, context, s.REPORT, s.RAW, s.receipt, args.phase == "verify", args.reserve_gb
    )
    print(s.REPORT, digest(s.REPORT), flush=True)


if __name__ == "__main__":
    main()
