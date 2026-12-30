"""Freeze observed-draft repairs after two launches of the complete model."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import launch_players as p


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("predict", "record", "verify", "check"))
    cli.add_argument("--fit")
    cli.add_argument("--picks")
    cli.add_argument("--models", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    a = cli.parse_args()
    if a.mode == "check":
        if not a.picks or any((a.fit, a.models, a.output, a.repeat)):
            cli.error("Give only --picks for checking the public commitments")
        note, _, _ = p.locked(a.picks)
        print(a.picks, note["questions"], note["picks"]["logits"], flush=True)
        return
    if not a.fit or not a.output or a.picks:
        cli.error("Give --fit and --output")
    if a.mode == "predict":
        if not a.models or a.repeat:
            cli.error("Use --models for one unscored prediction run")
        p.predict(
            a.models, a.output, a.checkpoints, a.fit, guard=a.guard_service, reserve=a.reserve_gb
        )
        return
    if not a.repeat or a.models:
        cli.error("Use --repeat to compare both outputs")
    p.pack(
        a.fit, a.checkpoints, a.output, a.repeat, verify=a.mode == "verify", reserve=a.reserve_gb
    )


if __name__ == "__main__":
    main()
