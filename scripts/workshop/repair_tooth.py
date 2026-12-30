"""Propose at most one correction to the combination of individual winners."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.workshop import tooth_repairer as player

g = player.g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=player.task.MODES, default="guided")
    p.add_argument("--policy", choices=("base", *g.ARMS[:3]), default="league")
    p.add_argument("--seed", type=int, choices=g.SEEDS)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--index", type=int, help="Zero-based test request. Default 0")
    group.add_argument(
        "--request",
        type=Path,
        help="JSON with request and feedback objects. Requires --live",
    )
    p.add_argument("--live", action="store_true", help="Run the original checkpoint on CUDA")
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--folder", type=Path, default=Path("artifacts/experiments/tooth-repairers"))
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
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32000:
            p.error("Expected a small regular request file")
        src = json.loads(path.read_bytes())
        if not isinstance(src, dict) or set(src) != {"request", "feedback"}:
            p.error("Supply exactly the request and feedback objects")
        request = g.Request(**src["request"])
        feedback = player.q.Feedback.unpack(src["feedback"])
        index = probes = None
    else:
        index = 0 if args.index is None else args.index
        request = player.q.TEST[g.integer(index, player.players.decoder.N)]
        seal = digest(player.b.OBS)
        probes = player.b.observations("test", seal)
        feedback = probes[index]
    player.validate(request, feedback)
    if args.live:
        result = player.predict(
            request,
            feedback,
            args.mode,
            args.policy,
            seed,
            args.folder,
            args.checkpoints,
            index=index,
            probes=probes,
            sha256=args.model_sha256,
            guard=args.guard_service,
        )
    else:
        pin = digest(player.players.PICKS)
        doc, _, probes = player.players.locked(pin, seal)
        result = dict(
            choices=pin,
            **player.recorded(
                doc, player.players.load(), probes, args.mode, args.policy, seed, index
            ),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
