"""Lock every query in all three orders or materialize only training activations."""

import argparse
import json
from pathlib import Path

from nanollm.workshop import exchange_prefix as enc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("tokens", "cache"))
    p.add_argument("--inventory", required=True)
    p.add_argument("--checkpoints", type=Path, default=enc.backbone.CHECKPOINTS)
    p.add_argument("--tokens")
    p.add_argument("--cache", type=Path)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    ops = p.add_mutually_exclusive_group(required=True)
    ops.add_argument("--record", action="store_true")
    ops.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.mode == "tokens":
        path = enc.RECEIPT
        if args.cache or args.tokens or path.is_symlink() or path.exists() == args.record:
            p.error("Use a new receipt or verify an existing one")
        data = enc.receipt(args.checkpoints, args.inventory, full=args.record)
        if args.record:
            enc.cache.budget(path.parent, args.reserve_gb, 1_000_000)
            enc.atomic_json(path, data)
        if enc.api.canonical(data) != enc.api.canonical(json.loads(path.read_bytes())):
            raise ValueError("Changed token manifest")
        for view, entry in data["orders"].items():
            row = entry["tokens"]
            print(view, row["rows"], row["tokens"], row["endpoints"], row["longest"])
        print(enc.digest(path))
        return
    if not args.tokens or not args.cache:
        p.error("Pass the public token digest and private training cache")
    result = enc.precompute(
        args.cache,
        args.checkpoints,
        args.inventory,
        args.tokens,
        guard=args.guard_service,
        reserve=args.reserve_gb,
        verify=args.verify,
    )
    print("train", result["sha256"], result["seconds"], flush=True)


if __name__ == "__main__":
    main()
