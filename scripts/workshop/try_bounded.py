"""Replay an exchange on CPU or use live GPT-OSS scoring for a new chain inventory."""

import json
from argparse import ArgumentParser
from pathlib import Path

from atompile import limited_lookup as db


def main():
    cli = ArgumentParser(description=__doc__)
    examples = cli.add_mutually_exclusive_group(required=True)
    examples.add_argument("--inventory", type=Path, help="One legal chain inventory")
    examples.add_argument("--index", type=int, choices=range(db.N), metavar="0..95")
    cli.add_argument("--player", choices=db.DESIGNERS, default=db.DEFAULT)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--gpu", action="store_true", help="Fresh independent prompts, with new batch boundaries"
    )
    modes.add_argument(
        "--cached", action="store_true", help="Use the exported code dictionary only"
    )
    cli.add_argument("--way", choices=db.q.WAYS)
    cli.add_argument("--folder", type=Path, default=db.SNAPSHOT)
    cli.add_argument("--model-sha256")
    cli.add_argument("--checkpoints", type=Path)
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--picks-sha256")
    a = cli.parse_args()
    if (
        a.gpu
        and a.way
        or not a.gpu
        and (a.checkpoints or a.guard_service)
        or not (a.cached or a.gpu)
        and a.model_sha256
        or (a.cached or a.gpu)
        and a.picks_sha256
    ):
        cli.error("Use only the settings for the chosen scoring mode")
    way = a.way or "unshared"
    if a.gpu or a.cached:
        row = db.read(a.inventory, 200_000) if a.inventory else db.inventories()[a.index]
        if a.gpu:
            from nanollm.workshop import limited_player

            result = limited_player.predict(
                row,
                a.player,
                a.folder,
                a.checkpoints or limited_player.backbone.CHECKPOINTS,
                sha256=a.model_sha256,
                guard=a.guard_service,
            )
            source = "live-unshared"
        else:
            result = db.cached(row, a.player, a.folder, way=way, sha256=a.model_sha256)
            source = "cached-" + way
    elif a.index is None:
        cli.error("For a custom inventory choose --gpu or --cached")
    else:
        result = db.replay(a.index, a.player, way=way, sha256=a.picks_sha256)
        source = "recorded-" + way
    print(
        json.dumps(
            dict(source=source if a.player != "prior" else "fixed", **result),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
