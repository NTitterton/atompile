"""Submit the fixed player and then check the three kinds of challenges."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import challenge_play as p


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("grade", "regrade", "predict", "record", "verify", "check"))
    cli.add_argument("--plan", required=True)
    cli.add_argument("--fixed", required=True)
    cli.add_argument("--primary", required=True)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--observed", required=True)
    cli.add_argument("--picks")
    cli.add_argument("--score")
    cli.add_argument("--models", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--checkpoints", type=Path, default=p.r.backbone.CHECKPOINTS)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    a = cli.parse_args()
    fields = {k for k in ("score", "models", "output", "repeat", "picks") if getattr(a, k)}
    needed = {
        "grade": {"picks", "score"},
        "regrade": {"picks", "score"},
        "predict": {"models", "output"},
        "record": {"output", "repeat"},
        "verify": {"output", "repeat"},
        "check": {"picks"},
    }
    if a.reverse and a.mode != "predict":
        cli.error("Only a prediction pass takes an order flag")
    if fields != needed[a.mode]:
        cli.error(
            "Unexpected arguments. Additional flags for "
            + a.mode
            + " "
            + str(sorted(needed[a.mode]))
        )
    p.main(a)


if __name__ == "__main__":
    main()
