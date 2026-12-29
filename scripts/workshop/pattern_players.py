"""Seal all Whole Pattern answers before running the test simulations."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import pattern_players as p


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--fit", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    if a.record:
        p.predict(
            a.models, a.output, a.checkpoints, a.fit, guard=a.guard_service, reserve=a.reserve_gb
        )
    note, data = p.proposals(a.output, a.checkpoints, a.fit)
    p.record(note, data, a.verify)
    pin = p.digest(p.PICKS)
    p.locked(pin)
    print(pin, note["questions"], note["picks"]["logits"], flush=True)


if __name__ == "__main__":
    main()
