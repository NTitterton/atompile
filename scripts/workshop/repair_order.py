"""Submit the nine registered sets of proposals before the next measurements."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import repair_order as p


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("tokens", "predict", "record", "verify", "check"))
    cli.add_argument("--plan", required=True)
    cli.add_argument("--turn", type=int, required=True, choices=p.x.ROUNDS)
    cli.add_argument("--observed", required=True)
    cli.add_argument("--picks")
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--models", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    a = cli.parse_args()
    fields = {k for k in ("reference", "models", "output", "repeat", "picks") if getattr(a, k)}
    needed = {
        "tokens": set(),
        "predict": {"reference", "models", "output"},
        "record": {"output", "repeat"},
        "verify": {"output", "repeat"},
        "check": {"picks"},
    }
    if fields != needed[a.mode]:
        cli.error(
            "Unexpected arguments. Additional flags for "
            + a.mode
            + " "
            + str(sorted(needed[a.mode]))
        )
    p.play(a)


if __name__ == "__main__":
    main()
