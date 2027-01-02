"""Commit the six matched design decisions without reading any test launches."""

import argparse
from pathlib import Path

from nanollm.workshop import outer_choices as game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("preflight", "predict", "repeat", "record", "verify", "check")
    )
    parser.add_argument("--fit")
    parser.add_argument("--view", choices=game.o.VIEWS)
    parser.add_argument("--checkpoints", type=Path, default=Path(".local/checkpoints"))
    parser.add_argument("--models", type=Path, default=Path("runs/outer-training"))
    parser.add_argument("--output", type=Path, default=Path("runs/outer-choices"))
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    parser.add_argument("--sha256")
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args()
    live = a.phase in ("predict", "repeat")
    replay = a.phase == "check"
    if bool(a.view) != live or bool(a.sha256) != replay or bool(a.fit) == replay:
        parser.error(
            "Check with --sha256 alone, otherwise give --fit. Only prediction traversals take --view."
        )
    if replay:
        print(game.choices.locked(a.sha256)["identical"])
        return
    if (
        a.output.is_symlink()
        or a.models.is_symlink()
        or a.output.resolve().is_relative_to(a.models.resolve())
        or a.models.resolve().is_relative_to(a.output.resolve())
    ):
        raise ValueError("Separate real inputs and output required")
    if live:
        context = game.setup(a.models, a.fit, a.checkpoints, a.view)
        folder = game.trainer.workdirs(a.models, a.view)[0]
        game.engine.predict(
            a.output / a.view,
            [folder],
            a.checkpoints,
            context,
            reverse=a.phase == "repeat",
            reserve=a.reserve_gb,
            guard=a.guard,
        )
    elif a.phase == "preflight":
        for view in game.o.VIEWS:
            context = game.setup(a.models, a.fit, a.checkpoints, view)
            print(view, len(context[1]), len(context[3]))
    else:
        game.record(a.output, a.models, a.fit, a.checkpoints, a.phase == "verify", a.reserve_gb)


if __name__ == "__main__":
    main()
