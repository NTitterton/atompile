"""Check the published Sectors and ranking players against every recorded decision."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import ranking_replay as replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=replay.pkg.STAGE)
    p.add_argument("--original", type=Path, default=replay.p.original.FOLDER)
    p.add_argument("--model-sha256")
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--record", type=Path)
    action.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.record and (args.record.exists() or args.record.is_symlink()):
        p.error("Supply a new replay destination")
    if args.verify and not args.verify.is_file():
        p.error("Missing replay")
    proof = replay.run(
        args.folder,
        args.original,
        args.checkpoints,
        sha256=args.model_sha256,
        guard=args.guard_service,
    )
    proof["script"] = digest(Path(__file__))
    if args.record or args.verify:
        league.ensure(args.record or args.verify, proof, verify=bool(args.verify))
    print(proof["model"], proof["checks"])


if __name__ == "__main__":
    main()
