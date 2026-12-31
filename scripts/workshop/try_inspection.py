"""Try one edit and its 48 possible inspections with recorded scores or the live model."""

import argparse
import json
from pathlib import Path

from atompile import inspection_release as layout

api = layout.api


def parse_request(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("Use a regular JSON file under 4 KiB")

    def unique(pairs):
        if len(pairs) != 2 or {k for k, _ in pairs} != {"draft", "initial"}:
            raise ValueError("Supply exactly draft and initial")
        return dict(pairs)

    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if type(obj) is not dict:
        raise ValueError("Supply a JSON object")
    return api.question(obj["draft"], obj["initial"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", choices=api.POLICIES, default="league")
    p.add_argument(
        "--seed", type=int, choices=api.SEEDS, help="Omit for the mean of three log policies"
    )
    p.add_argument("--case", choices=api.p.CASES, default="observed")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--index", type=int)
    inputs.add_argument(
        "--request", type=Path, help="Use --live to score a new draft and 128 trits"
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Gear Inspections tables for a CPU replay")
    source.add_argument(
        "--folder", type=Path, help="Inspection Players archive with recorded logits"
    )
    p.add_argument("--manifest", help="Gear Inspections manifest SHA-256")
    p.add_argument("--model-sha256", help="Inspection Players manifest SHA-256")
    p.add_argument("--live", action="store_true")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    i = 0 if args.index is None else args.index
    if args.policy == "base" and args.seed is not None:
        p.error("The unmodified model has no seed")
    if args.archive and (args.live or args.model_sha256):
        p.error("Use --archive for a table replay only")
    if args.manifest and not args.archive:
        p.error("Use --manifest with --archive")
    if not args.live and (args.request or args.checkpoints or args.guard_service):
        p.error("A new input or GPU options require --live")
    folder = args.folder or Path("artifacts/experiments/inspection-players")
    if args.archive:
        db = api.m.evidence(args.archive, sha256=args.manifest)
        out = api.recorded(db, i, args.policy, args.seed, case=args.case)
    elif not args.live:
        out = layout.recorded(
            folder, i, args.policy, args.seed, case=args.case, sha256=args.model_sha256
        )
    else:
        if args.request:
            if args.case != "observed":
                p.error("Use shifted with an index only")
            request = parse_request(args.request)
            i = None
        else:
            layout.receipt(folder, args.model_sha256)
            request = layout.request(layout.questions(folder), i, args.case)
        from nanollm.posttrain import backbone
        from nanollm.workshop import inspection_duel as player

        out = player.predict(
            request,
            args.policy,
            args.seed,
            folder,
            args.checkpoints or backbone.CHECKPOINTS,
            index=i,
            sha256=args.model_sha256,
            guard=args.guard_service,
        )
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
