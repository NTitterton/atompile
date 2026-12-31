"""Score one legal repair using saved CPU readouts or the live GPT-OSS adapters."""

import argparse
import json
from pathlib import Path

from atompile import neighbor_policy as api


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=api.POLICIES, default="league")
    p.add_argument("--seed", type=int, choices=api.SEEDS)
    p.add_argument(
        "--swapped", action="store_true", help="Replay the diagnostic with feedback shifted by one"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--index", type=int)
    group.add_argument("--request", type=Path, help="JSON with draft and passed. Requires --live.")
    p.add_argument("--archive", type=Path, default=api.games.DIRECTORY)
    p.add_argument("--manifest")
    p.add_argument("--live", action="store_true")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--folder", type=Path, default=Path("artifacts/experiments/neighbor-players"))
    p.add_argument("--model-sha256")
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    index = 0 if args.index is None else args.index
    seed = args.seed
    if args.policy in api.c.ARMS and seed is None:
        seed = api.SEEDS[0]
    if args.policy in ("base", "ensemble") and seed is not None:
        p.error("Choose a seed only for an individual trained policy")
    if not args.live:
        if args.request or args.model_sha256 or args.guard_service or args.checkpoints:
            p.error("Use --live for new inputs or GPU options")
        db = api.games.evidence(args.archive, sha256=args.manifest)
        reply = api.recorded(
            db, index, args.policy, seed, case="swapped" if args.swapped else "observed"
        )
    else:
        from nanollm.posttrain import backbone
        from nanollm.workshop import neighbor_policy as player

        if args.swapped or args.manifest and args.request:
            p.error("Use --swapped only for saved predictions and --manifest with the table inputs")

        if args.request:
            path = args.request
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
                p.error("Use a regular JSON file under 4 KiB")
            obj = json.loads(path.read_bytes())
            if not isinstance(obj, dict) or set(obj) != {"draft", "passed"}:
                p.error("Supply exactly draft and passed")
            request = api.question(obj["draft"], obj["passed"])
            i = None
        else:
            db = api.games.evidence(args.archive, sha256=args.manifest)
            request = api.reserved(db, index)
            i = index
        reply = player.predict(
            request,
            args.policy,
            seed,
            args.folder,
            args.checkpoints or backbone.CHECKPOINTS,
            index=i,
            sha256=args.model_sha256,
            guard=args.guard_service,
        )
    print(json.dumps(reply, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
