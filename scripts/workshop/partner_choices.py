"""Re-encode balanced prompts, then add fourteen assignments to the two archived ones."""

import argparse
from pathlib import Path

from nanollm.workshop import partner_choices as run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=(
            "tokens",
            "rebuild",
            "preflight",
            "predict",
            "repeat",
            "record",
            "verify",
            "check",
        ),
    )
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--inputs")
    p.add_argument("--reference")
    p.add_argument("--band", type=int, choices=range(len(run.q.BANDS)))
    p.add_argument("--models", type=Path, default=Path("runs/separate-fit/players"))
    p.add_argument("--output", type=Path, default=run.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256")
    p.add_argument("--guard", action="store_true")
    args = p.parse_args()
    phase = args.phase
    if (phase in ("predict", "repeat")) != (args.band is not None):
        p.error("Use one --band per prediction or repeat")
    if phase == "check":
        if not args.sha256:
            p.error("Supply the decision report digest")
        print(run.q.locked(args.sha256)["readouts"])
        return
    if phase in ("tokens", "rebuild"):
        if not args.checkpoints:
            p.error("Supply the checkpoint directory")
        run.tokenize(args.checkpoints, phase == "rebuild", args.reserve_gb)
        return
    if not args.inputs or not args.reference:
        p.error("Supply the input receipt and the Compact Cuts decision digest")
    doc = run.q.registered(args.inputs)
    anchor = run.q.parent(doc, args.reference)
    if phase in ("record", "verify"):
        run.record(args.output, doc, anchor, phase == "verify", args.reserve_gb)
        return
    if not args.checkpoints:
        p.error("Supply the checkpoint directory")
    work = run.setup(args.checkpoints, args.models, doc, anchor)
    if phase == "preflight":
        print([len(work(i)[1]) for i in range(len(run.q.BANDS))], run.q.ADDED)
        return
    root = run.folder(args.output, args.band)
    root.parent.mkdir(parents=True, exist_ok=True)
    run.old.predict(
        root,
        [args.models],
        args.checkpoints,
        work(args.band),
        reverse=phase == "repeat",
        reserve=args.reserve_gb,
        guard=args.guard,
    )


if __name__ == "__main__":
    main()
