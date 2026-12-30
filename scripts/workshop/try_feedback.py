"""Compare the two Load Feedback prompts with the same measurements."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.workshop import feedback_designer as player
from nanollm.workshop import feedback_package as pkg

g = player.g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--view", choices=player.m.VIEWS, default="informed")
    p.add_argument(
        "--trained",
        choices=player.m.VIEWS,
        default="informed",
        help="Saved controls or new adapters",
    )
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
    p.add_argument("--folder", type=Path, default=Path("artifacts/experiments/feedback-designers"))
    p.add_argument("--model-sha256")
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    seed = args.seed
    if args.policy != "base" and seed is None:
        seed = g.SEEDS[0]
    if args.policy == "base" and seed is not None:
        p.error("Use base without a seed")
    if not args.live and (args.request is not None or args.guard_service):
        p.error("Use --live for new requests or the service guard")
    if args.live and args.trained != "informed":
        p.error("Live inference here uses the informed weights. Use the paired replay to run both.")
    if args.request is not None:
        path = args.request
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32000:
            p.error("Expected a small regular request file")
        src = json.loads(path.read_bytes())
        if not isinstance(src, dict) or set(src) != {"request", "feedback"}:
            p.error("Supply exactly the request and feedback objects")
        request = player.api.Request(**src["request"])
        feedback = player.api.q.Feedback.unpack(src["feedback"])
        index = probes = None
    else:
        index = 0 if args.index is None else args.index
        request = player.api.REQUESTS[g.integer(index, player.m.N)]
        probes = player.p.inputs.observations(digest(player.p.inputs.REPORT))
        feedback = probes[index]
    player.task(request, feedback, args.view)
    if args.live:
        result = player.predict(
            request,
            feedback,
            args.policy,
            seed,
            args.folder,
            args.checkpoints,
            index=index,
            probes=probes,
            sha256=args.model_sha256,
            guard=args.guard_service,
            view=args.view,
        )
    else:
        receipt = pkg.verify(args.folder, args.model_sha256)
        doc = pkg.fit.read(args.folder / "choices.json")
        raw = pkg.values(args.folder, doc)
        result = dict(
            model=receipt["sha256"],
            choices=digest(player.p.PICKS),
            **player.recorded(doc, raw, probes, args.policy, seed, index, args.view, args.trained),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
