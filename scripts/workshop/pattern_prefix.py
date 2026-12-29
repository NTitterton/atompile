"""Validate every digit at every position or build the Whole Pattern training cache."""

import argparse
from pathlib import Path

from nanollm.workshop import pattern_prefix as enc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    for command in ("tokens", "record", "verify"):
        op.add_argument("--" + command, action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoints", type=Path, default=enc.backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.tokens:
        if a.cache:
            p.error("Do not provide a cache with --tokens")
        for part in enc.game.PARTS:
            _, batch, _ = enc.prepare(part, a.checkpoints, exhaustive=True)
            print(part, batch.description, flush=True)
        return
    if not a.cache:
        p.error("Pass the training --cache directory")
    result = enc.precompute(
        a.cache, a.checkpoints, guard=a.guard_service, reserve=a.reserve_gb, verify=a.verify
    )
    print(result["sha256"], result["seconds"], result["plan"]["tokens"]["tokens"], flush=True)


if __name__ == "__main__":
    main()
