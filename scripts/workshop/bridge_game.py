"""Build a reproducible training index for transferring from one restoration to two."""

from __future__ import annotations

import argparse

from atompile import bridge_game as game
from atompile.fetch import digest

if __package__:
    from . import restored_paths as files
else:
    import restored_paths as files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    parser.add_argument("--interactions", required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    d, _, _ = game.document(args.interactions, args.training)
    body = game.tb.encode(d)
    dst = game.DATA
    if args.mode == "record":
        files.budget(dst.parent, args.reserve_gb, game.LIMIT)
        files.save(dst, body, game.LIMIT)
    if dst.is_symlink() or dst.stat().st_size > game.LIMIT or dst.read_bytes() != body:
        raise ValueError("Different training game")
    print(digest(dst), d["eligible"], d["missing"], d["groups"], d["inactive"])


if __name__ == "__main__":
    main()
