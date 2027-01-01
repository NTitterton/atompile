"""Freeze the finalist query batch and reproduce the selection of force trials."""

import argparse
from pathlib import Path

from atompile import evolved_players as game


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("questions", "confirm", "predict", "repeat", "record", "verify", "check")
    )
    for field in ("plan", "search", "picks"):
        parser.add_argument("--" + field)
    for field in ("models", "checkpoints", "output"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args(argv)
    prepare = a.phase in ("questions", "confirm")
    if (
        bool(a.plan) != (a.phase != "questions")
        or bool(a.search) != prepare
        or bool(a.picks) != (a.phase == "check")
    ):
        parser.error("Supply exactly the pins needed for this phase")
    if a.phase == "check":
        _, vote = game.locked(a.plan, a.picks)
        print("checked", vote["cases"], vote["scores"], len(vote["jobs"]))
        return

    from nanollm.workshop import evolved_players as gpu

    predicting = a.phase in ("predict", "repeat")
    if (prepare or predicting) and not a.checkpoints:
        parser.error("Use --checkpoints for prompt encoding or inference")
    if prepare:
        gpu.questions(a.checkpoints, a.search, a.plan, a.reserve_gb)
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
