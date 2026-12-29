"""Choose a legal exchange from one JSON inventory or recover an existing proposal."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.workshop import exchange_package as pkg
from nanollm.workshop import exchange_player as player


def custom(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 200000:
        raise ValueError("Expected one regular inventory file")
    row = json.loads(path.read_bytes())
    player.api.check(row)
    if not row["pairs"]:
        raise ValueError("No legal move")
    return row


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    which = arg.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--index", type=int, help="Zero-based index among nonempty evaluation inventories"
    )
    which.add_argument(
        "--inventory", type=Path, help="Single inventory as produced by exchange_tables.inventory"
    )
    arg.add_argument("--view", choices=player.t.VIEWS, default="original")
    arg.add_argument("--policy", choices=("base", *player.t.ARMS[:3]), default="league")
    arg.add_argument("--seed", type=int, choices=player.t.SEEDS)
    arg.add_argument("--gpu", action="store_true")
    arg.add_argument("--folder", type=Path, default=pkg.STAGE)
    arg.add_argument("--model-sha256")
    arg.add_argument("--guard-service", action="store_true")
    arg.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    a = arg.parse_args()
    if a.policy != "base" and a.seed is None:
        a.seed = player.t.SEEDS[0]
    player.key(a.policy, a.seed)
    expected = None
    if a.inventory is not None:
        if not a.gpu:
            arg.error("Use --gpu for a new inventory")
        row = custom(a.inventory)
    else:
        note, raw, cases, _ = player.p.locked(digest(player.p.j.DECISIONS))
        expected = player.recorded(cases, note, raw, a.view, a.policy, a.seed, a.index)
        row = cases[a.index][1]
    if a.gpu:
        answer = player.predict(
            row,
            a.view,
            a.policy,
            a.seed,
            a.folder,
            a.checkpoints,
            sha256=a.model_sha256,
            guard=a.guard_service,
        )
        if expected and any(answer[k] != v for k, v in expected.items() if k != "index"):
            raise ValueError("Prediction differs from recorded decision")
    else:
        answer = expected
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
