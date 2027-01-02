"""Lock predictions from the matched 120B designers on the 480 fresh test questions."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import reward_choices as code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("tokens", "rebuild", "predict", "repeat", "record", "verify"))
    p.add_argument("--questions", required=True)
    p.add_argument("--tokens")
    p.add_argument("--fit")
    p.add_argument("--parent", type=Path, default=Path("runs/brake-players"))
    p.add_argument("--models", type=Path, default=Path("runs/reward-players"))
    p.add_argument("--output", type=Path, default=Path("runs/reward-answers"))
    p.add_argument("--checkpoints", required=True, type=Path)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--guard", action="store_true")
    args = p.parse_args()
    if args.phase in ("tokens", "rebuild"):
        if args.tokens or args.fit:
            p.error("Prepare tokens before reading a new fit")
        return code.tokens(
            args.questions, args.checkpoints, args.phase == "rebuild", args.reserve_gb
        )
    if not args.fit or not args.tokens:
        p.error("Use --tokens and --fit for the registered prediction stages")
    ctx = code.setup(
        args.questions, args.tokens, args.fit, args.parent, args.models, args.checkpoints
    )
    if args.phase in ("predict", "repeat"):
        return code.engine.predict(
            args.output,
            [args.parent, args.models],
            args.checkpoints,
            ctx,
            reverse=args.phase == "repeat",
            reserve=args.reserve_gb,
            guard=args.guard,
        )
    s = code.study
    code.engine.record(
        args.output, ctx, s.REPORT, s.RAW, s.receipt, args.phase == "verify", args.reserve_gb
    )
    summary = s.locked(digest(s.REPORT))
    print(summary["measurement"]["unique"], summary["identical"], flush=True)


if __name__ == "__main__":
    main()
