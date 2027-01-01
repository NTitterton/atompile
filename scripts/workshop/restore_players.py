"""Score the 97 markers twice, freeze nominations and replay every choice."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import restore_players as game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inputs", "first", "repeat", "record", "verify", "check"))
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--weights", type=Path, default=Path("artifacts/experiments/bounded-players")
    )
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--inventory")
    parser.add_argument("--choices")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.phase == "check":
        if not args.choices:
            parser.error("Check the --choices digest")
        doc = game.locked(args.choices)
        print(args.choices, len(doc["players"]), len(doc["jobs"]), doc["logits"])
        return
    if args.checkpoints is None or (args.phase != "inputs" and args.root is None):
        parser.error("Specify --checkpoints and a separate --root for the paired runs")
    from nanollm.workshop import restore_players as run

    if args.phase == "inputs":
        run.check_weights(args.checkpoints, args.weights)
    elif args.phase in ("first", "repeat"):
        run.predict(args.phase, args.checkpoints, args.weights, args.root, args.reserve_gb)
    elif args.inventory:
        run.record(
            args.checkpoints, args.root, args.inventory, args.phase == "verify", args.reserve_gb
        )
    else:
        parser.error("Supply the verified --inventory to produce the nominations")


if __name__ == "__main__":
    main()
