"""Choose an adjusted mounting and predict a difficult start on the same installation."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain.backbone import CHECKPOINTS
from nanollm.rival.command import read
from nanollm.workshop import drive_replay, shims
from nanollm.workshop import shim_player as player
from nanollm.workshop.shim_package import STAGE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="New output directory")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--recorded", type=int, metavar="INDEX", help="Replay a deployment, 0 through 255"
    )
    mode.add_argument(
        "--request", type=Path, help="Use only the installation from a drives request"
    )
    mode.add_argument("--demo", action="store_true", help="Run both roles on a new seed-17 draw")
    p.add_argument("--policy", choices=player.DESIGNERS, default="league")
    p.add_argument(
        "--seed",
        type=int,
        choices=shims.settings()["fit"]["seeds"],
        default=shims.settings()["fit"]["seeds"][0],
    )
    p.add_argument("--model-sha256")
    p.add_argument("--folder", type=Path)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    if args.dest.exists() or args.dest.is_symlink():
        p.error("Use a new directory")
    if args.recorded is not None:
        if args.model_sha256 or args.folder or args.checkpoints or args.guard_service:
            p.error("Use GPU options only with --request or --demo")
        doc = player.recorded(args.recorded, args.seed, args.policy)
        source = dict(kind="recorded", id=args.recorded, choices=digest(shims.SEAL))
    else:
        site = (
            shims.game.draw(17, count=1)[0]
            if args.demo
            else drive_replay.request(read(args.request))[1]
        )
        doc, sha = player.predict(
            site,
            args.seed,
            args.policy,
            args.folder or STAGE,
            args.checkpoints or CHECKPOINTS,
            sha256=args.model_sha256,
            guard=args.guard_service,
        )
        source = dict(
            kind="inference", model=sha, input="seed-17" if args.demo else digest(args.request)
        )
    player.save(args.dest, doc, source)
    for key in ("primary", "alternate"):
        item = doc[key]
        print(
            key,
            args.policy,
            item["mounting"],
            item["request"]["machine"],
            "tester",
            item["tester"],
            item["expected_drive"],
            item["expected_case"],
        )
    print("Run nanollm drives with --request", args.dest / "request.json")


if __name__ == "__main__":
    main()
