"""Register signed repair inputs, predict, verify schedules and replay force costs."""

import argparse
from pathlib import Path

from atompile import miss_transfer as t


def main(argv=None):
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
    for field in ("plan", "screen", "picks", "restored", "supports", "bridges"):
        parser.add_argument("--" + field)
    for field in ("models", "checkpoints", "output"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args(argv)
    prepare = a.phase in ("questions", "confirm")
    reading = a.phase in ("check", "grade", "replay")
    grades = a.phase in ("grade", "replay")
    if (
        bool(a.plan) != (a.phase != "questions")
        or bool(a.screen) != prepare
        or bool(a.picks) != reading
        or any(bool(v) != grades for v in (a.restored, a.supports, a.bridges))
    ):
        parser.error("Supply exactly the pins needed for this phase")
    if grades:
        pins = dict(zip(t.q.STUDIES, (a.restored, a.supports, a.bridges), strict=True))
        out = t.grade(a.plan, a.picks, pins)
        t.record(t.RESULT, out, a.phase == "replay")
        print("transfer", out["study"]["effect"])
        return
    if reading:
        _, vote = t.recover(a.plan, a.picks)
        print("drawings", vote["cases"], "methods", len(vote["schedule"]["orders"]))
        return

    from nanollm.workshop import miss_players as gpu

    predicting = a.phase in ("predict", "repeat")
    if (prepare or predicting) and not a.checkpoints:
        parser.error("Use --checkpoints for prompt encoding or inference")
    if prepare:
        gpu.questions(a.checkpoints, a.screen, a.plan, a.reserve_gb)
        return
    if not a.output:
        parser.error("Supply --output for local predictions")
    if predicting:
        if not a.models:
            parser.error("Supply --models for the original 18 adapters")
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
