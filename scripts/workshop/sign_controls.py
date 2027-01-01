"""Replay exact reference groups on the First Miss and Evolving Paths ballots."""

import argparse
from pathlib import Path

from atompile import sign_controls as rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(rules.STUDIES))
    parser.add_argument(
        "phase", choices=("inputs", "predict", "repeat", "record", "verify", "check")
    )
    parser.add_argument("--plan", required=True)
    parser.add_argument("--picks")
    parser.add_argument("--proof")
    for f in ("checkpoints", "output", "models"):
        parser.add_argument("--" + f, type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args(argv)
    infer = args.phase in ("predict", "repeat")
    verify = args.phase == "check"
    if (
        not rules.t.fingerprint(args.plan)
        or bool(args.models) != infer
        or bool(args.checkpoints) != (infer or args.phase == "inputs")
        or bool(args.output) != (infer or args.phase in ("record", "verify"))
        or bool(args.proof) != verify
        or bool(args.picks) != verify
        or (args.guard and not infer)
    ):
        parser.error("Specify only the required inputs for the phase")
    if verify:
        comparison = rules.check(args.study, args.plan, args.picks, args.proof)
        print("mixed differences", comparison["changed"], "of", comparison["total"])
        return
    from nanollm.workshop import sign_controls as model

    if args.phase == "inputs":
        doc, *_ = model.inputs(args.study, args.plan, args.checkpoints)
        print("control inputs", len(doc["panel"]["control"]))
    elif infer:
        model.predict(
            args.study,
            args.plan,
            args.output,
            args.models,
            args.checkpoints,
            reverse=args.phase == "repeat",
            reserve=args.reserve_gb,
            guard=args.guard,
        )
    else:
        model.record(
            args.study,
            args.plan,
            args.output,
            verify=args.phase == "verify",
            reserve=args.reserve_gb,
        )


if __name__ == "__main__":
    main()
