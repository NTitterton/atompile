"""Register the torque questions, freeze the predictions, then score against Tested Torque."""

import argparse
from pathlib import Path

from atompile import torque_bids as t
from atompile.fetch import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "questions",
            "confirm",
            "predict",
            "repeat",
            "record",
            "verify",
            "check",
            "grade",
            "replay",
        ),
    )
    parser.add_argument("--plan")
    parser.add_argument("--picks")
    parser.add_argument("--measured")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args()
    if bool(a.plan) != (a.phase != "questions"):
        parser.error("Supply --plan for every step after questions")
    if bool(a.measured) != (a.phase in ("grade", "replay")):
        parser.error("Supply --measured only at grading or replay")
    if a.phase in ("check", "grade", "replay"):
        if not a.picks:
            parser.error("Specify --picks to check or score the forecasts")
        if a.phase == "check":
            rows, methods = t.recover(a.plan, a.picks)
            print("checked", len(rows), len(methods["bids"]))
            return
        result = t.result(a.plan, a.picks, a.measured)
        if a.phase == "grade":
            t.write(t.RESULT, result, 500_000)
        if t.RESULT.is_symlink() or t.RESULT.read_bytes() != t.p.encode(result):
            raise ValueError("Different score file")
        print("graded", digest(t.RESULT), result["primary_pN_nm"])
        return
    from nanollm.workshop import torque_bids as gpu

    if a.phase in ("questions", "confirm", "predict", "repeat") and a.checkpoints is None:
        parser.error("Specify --checkpoints to use the original tokenizer")
    if a.phase in ("questions", "confirm"):
        gpu.questions(a.checkpoints, a.plan, a.reserve_gb)
        return
    if a.output is None:
        parser.error("Specify --output for local predictions")
    if a.phase in ("predict", "repeat"):
        if a.models is None:
            parser.error("Specify --models for the original 18 adapters")
        gpu.predict(
            a.output,
            a.models,
            a.checkpoints,
            a.plan,
            reverse=a.phase == "repeat",
            reserve=a.reserve_gb,
            guard=a.guard,
        )
    else:
        gpu.record(a.output, a.plan, verify=a.phase == "verify", reserve=a.reserve_gb)


if __name__ == "__main__":
    main()
