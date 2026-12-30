"""Reload all Load Feedback adapters and check every test logit on the original GPU stack."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import feedback_package as pkg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=pkg.STAGE)
    p.add_argument("--model-sha256")
    p.add_argument("--controls", type=Path, default=pkg.old.STAGE)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--record", type=Path)
    action.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.record and (args.record.exists() or args.record.is_symlink()):
        p.error("Use a new replay path")
    if args.verify and (args.verify.is_symlink() or not args.verify.is_file()):
        p.error("Expected a completed check")
    result = pkg.replay(
        args.folder,
        args.checkpoints,
        args.controls,
        sha256=args.model_sha256,
        guard=args.guard_service,
    )
    result["script"] = digest(Path(__file__))
    if args.record or args.verify:
        league.ensure(args.record or args.verify, result, verify=bool(args.verify))
    print(result["model"], result["predictions"], result["logits"])


if __name__ == "__main__":
    main()
