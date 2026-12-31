"""Check a matched-length instruction change on the unshifted protection task."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import repair_instruction as p


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode", choices=("tokens", "predict", "record", "verify", "check", "grade", "regrade")
    )
    cli.add_argument("--grade")
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--picks")
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--models", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--checkpoints", type=Path, default=p.old.backbone.CHECKPOINTS)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    a = cli.parse_args()
    fields = {
        k for k in ("reference", "models", "output", "repeat", "picks", "grade") if getattr(a, k)
    }
    needed = {
        "tokens": set(),
        "predict": {"reference", "models", "output"},
        "record": {"output", "repeat"},
        "verify": {"output", "repeat"},
        "check": {"picks"},
        "grade": {"picks", "grade"},
        "regrade": {"picks", "grade"},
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
    p.submit(a, p.study())


if __name__ == "__main__":
    main()
