"""Rank an eight-path menu. Stored scores run without a GPU or the full checkpoint."""

import argparse
import json
from pathlib import Path

from atompile import bridge_release as layout

api = layout.api


def parse_request(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("Use a regular JSON file no larger than 16 KiB")

    def unique(pairs):
        if len(pairs) != 2 or {k for k, _ in pairs} != {"level", "programs"}:
            raise ValueError("Supply exactly level and programs")
        return dict(pairs)

    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if type(obj) is not dict:
        raise ValueError("Supply a JSON object")
    return obj


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("artifacts/experiments") / layout.NAME)
    p.add_argument("--model-sha256")
    p.add_argument("--request", type=Path, help="JSON object with level and programs")
    p.add_argument(
        "--print-menu",
        type=int,
        choices=api.m.LEVELS,
        help="Print an example request for this carbon saving",
    )
    p.add_argument("--policy", choices=api.POLICIES, default="league")
    p.add_argument("--seed", type=int, choices=api.p.SEEDS)
    p.add_argument(
        "--live", action="store_true", help="Recompute the requested interaction batches on the GPU"
    )
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args(argv)
    if args.live != bool(args.checkpoints) or (args.guard_service and not args.live):
        p.error("Use --live and --checkpoints together")
    if args.print_menu and (args.request or args.live or args.seed is not None):
        p.error("Print a menu separately from scoring")
    try:
        api.required(args.policy, args.seed)
        menu = parse_request(args.request) if args.request else None
        if args.live:
            from nanollm.workshop import bridge_duel as gpu

            result = gpu.predict(
                menu,
                args.policy,
                args.seed,
                args.folder,
                args.checkpoints,
                sha256=args.model_sha256,
                guard=args.guard_service,
            )
        else:
            stamp = layout.receipt(args.folder, args.model_sha256)
            if args.print_menu:
                result = api.example(layout.note(args.folder), args.print_menu)
            else:
                result = dict(
                    model=stamp["sha256"],
                    **layout.decision(args.folder, menu, args.policy, args.seed),
                )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
