"""Prepare forecast tokens, repeat scores and lock the answers before any new measurement."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import tooth_grades as tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("tokens", "rebuild", "predict", "repeat", "record", "verify")
    )
    parser.add_argument("--plan", required=True)
    parser.add_argument("--tokens")
    parser.add_argument("--models", type=Path, default=Path("runs/brake-players"))
    parser.add_argument("--output", type=Path, default=Path("runs/tooth-forecasts"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if a.phase in ("tokens", "rebuild"):
        if a.tokens is not None:
            parser.error("Tokenization precedes predictions")
        return tool.write(a.plan, a.checkpoints, a.phase == "rebuild", a.reserve_gb)
    if not a.tokens:
        parser.error("Use the locked token report")
    context = tool.setup(a.plan, a.tokens, a.checkpoints, a.models)
    if a.phase in ("predict", "repeat"):
        return tool.engine.predict(
            a.output,
            [a.models],
            a.checkpoints,
            context,
            reverse=a.phase == "repeat",
            reserve=a.reserve_gb,
            guard=a.guard,
        )
    task = tool.task
    tool.engine.record(
        a.output, context, task.READOUT, task.RAW, task.receipt, a.phase == "verify", a.reserve_gb
    )
    report = task.locked(digest(task.READOUT))
    print(report["readouts"], report["decisions"], flush=True)


if __name__ == "__main__":
    main()
