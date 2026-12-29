"""Measure Inkling on the sealed practice prompts. Never read practice labels."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import cache
from nanollm.workshop import inkling_practice as p

s = p.study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("inputs", "record", "replay", "check"))
    cli.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--seal", required=True)
    cli.add_argument("--guard-service", action="store_true")
    args = cli.parse_args()
    if args.action in ("record", "inputs") and args.seal != s.PIN:
        cli.error("Use the extra participant protocol digest")
    if args.action == "inputs":
        cfg, rows, seq = p.prepare(args.checkpoints)
        print(len(rows), sum(map(len, seq)), cfg["encoding"])
        return
    first = None
    if args.action != "record":
        first = s.read(s.RECORD, args.seal)
        if first["code"] != p.code():
            raise ValueError("Code changed since first pass")
    if args.action != "check":
        path = s.RECORD if args.action == "record" else s.REPEAT
        if path.is_symlink() or path.exists():
            cli.error("Already recorded")
        cache.budget(path.parent, args.reserve_gb, 2_000_000)
        doc = p.play(args.checkpoints, args.action, args.guard_service)
        cache.budget(path.parent, args.reserve_gb, 2_000_000)
        with path.open("xb") as f:
            f.write(s.packet.encode(doc))
        if s.read(path, digest(path)) != doc:
            raise ValueError("Different saved report")
        print("captured", args.action, digest(path), round(doc["forward_seconds"], 3), flush=True)
    if args.action != "record":
        audit = s.compare(first, s.read(s.REPEAT, digest(s.REPEAT)))
        print(audit)
        if not audit["identical"]:
            raise ValueError("The two passes differ")


if __name__ == "__main__":
    main()
