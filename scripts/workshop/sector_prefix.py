"""Check GPT-OSS prompt lengths or compute the Sectors training prefix."""

import argparse
from pathlib import Path

from nanollm.posttrain import backbone
from nanollm.workshop import sector_prefix as enc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--guard-service", action="store_true")
    op = parser.add_mutually_exclusive_group(required=True)
    for action in ("tokens", "record", "verify"):
        op.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    if args.tokens:
        if args.cache:
            parser.error("No cache for a length check")
        rows = enc.inputs.load_menus(enc.MENUS)
        rendered = []
        for mode in ("train", *enc.game.MODES):
            task = "train" if mode == "train" else "test"
            obs = [enc.game.observe(r) for r in rows[task]]
            _, tokens, plan = enc.prepare(obs, args.checkpoints, mode)
            print(mode, plan["tokens"], flush=True)
            rendered.extend(enc.game.prompt(o, "ordered" if mode == "train" else mode) for o in obs)
        if len(set(rendered)) != len(rendered):
            raise ValueError("Duplicate observations after relabelling")
        return
    if not args.cache:
        parser.error("Set a cache folder")
    note = enc.precompute(
        args.cache,
        args.checkpoints,
        guard=args.guard_service,
        reserve=args.reserve_gb,
        verify=args.verify,
    )
    print(note["sha256"], note["plan"]["tokens"]["tokens"], note["seconds"])


if __name__ == "__main__":
    main()
