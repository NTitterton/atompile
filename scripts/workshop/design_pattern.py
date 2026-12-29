"""Pick all 16 cuts from recorded scores, or run GPT-OSS with a verified adapter."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.workshop import pattern_player as player

g = player.g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=("base", *g.ARMS[:3]), default="league")
    p.add_argument("--seed", type=int, choices=g.SEEDS)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--index", type=int, help="Zero-based test request. Default 0")
    group.add_argument(
        "--request",
        type=Path,
        help="JSON fields span, axial, register, phase and first. Requires --live",
    )
    p.add_argument("--live", action="store_true", help="Run the original checkpoint on CUDA")
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--folder", type=Path, default=Path("artifacts/experiments/pattern-players"))
    p.add_argument("--model-sha256")
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    seed = args.seed
    if args.policy != "base" and seed is None:
        seed = g.SEEDS[0]
    if args.policy == "base" and seed is not None:
        p.error("Use base without a seed")
    if not args.live and (args.request is not None or args.guard_service or args.model_sha256):
        p.error("Use --live for new requests or model options")
    if args.request is not None:
        path = args.request
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
            p.error("Expected a small regular request file")
        request = g.Request(**json.loads(path.read_bytes()))
        index = None
    else:
        index = 0 if args.index is None else args.index
        request = g.requests("test")[g.integer(index, player.choices.N)]
    if args.live:
        result = player.predict(
            request,
            args.policy,
            seed,
            args.folder,
            args.checkpoints,
            index=index,
            sha256=args.model_sha256,
            guard=args.guard_service,
        )
    else:
        doc = player.fit.read(player.p.PICKS)
        raw = player.p.read_logits(player.p.LOGITS)
        if (
            doc["payload"] != player.p.t.a.stamp(raw)
            or doc["picks"] != player.choices.decode(raw, player.choices.N)[0]
        ):
            raise ValueError("Changed logits or decisions")
        result = dict(
            choices=digest(player.p.PICKS), **player.recorded(doc, raw, args.policy, seed, index)
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
