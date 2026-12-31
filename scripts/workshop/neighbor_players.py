"""Freeze new repairs for the same drafts with real and shifted feedback."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import neighbor_players as p


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("predict", "record", "verify", "check", "tokens"))
    cli.add_argument("--fit")
    cli.add_argument("--plan")
    cli.add_argument("--observed")
    cli.add_argument("--picks")
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--models", type=Path)
    cli.add_argument("--case", choices=p.moves.CASES)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--repeat", type=Path)
    cli.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    a = cli.parse_args()
    ids = (a.plan, a.observed, a.fit)
    if a.mode == "check":
        if not a.picks or any((*ids, a.output, a.repeat, a.reference, a.models, a.case)):
            cli.error("Only --picks is required for checking published scores")
        note, _, _ = p.locked(a.picks)
        print(a.picks, note["questions"], note["picks"]["logits"], flush=True)
        return
    if a.picks or not all(ids):
        cli.error("Give --fit, --plan and --observed")
    if a.mode == "tokens":
        if any((a.output, a.repeat, a.reference, a.models, a.case)):
            cli.error("Token verification needs no models or prediction folders")
        _, model = p.sealed(a.fit)
        inputs = p.observed(a.plan, a.observed)
        for mode in p.moves.CASES:
            _, _, ctx = p.prepare(model, inputs, a.checkpoints, mode, exhaustive=True)
            print(mode, p.game.stamp(ctx), ctx["tokens"]["tokens"], flush=True)
    elif a.mode == "predict":
        if not all((a.reference, a.models, a.output, a.case)) or a.repeat:
            cli.error("Use --reference, --models, --output and --case for a single prediction run")
        p.predict(
            (a.reference, a.models),
            a.output / a.case,
            a.checkpoints,
            *ids,
            a.case,
            guard=a.guard_service,
            reserve=a.reserve_gb,
        )
    else:
        if not a.repeat or not a.output or any((a.reference, a.models, a.case)):
            cli.error("Use --output and --repeat to compare both passes")
        p.pack(
            (a.output, a.repeat),
            a.checkpoints,
            *ids,
            verify=a.mode == "verify",
            reserve=a.reserve_gb,
        )


if __name__ == "__main__":
    main()
