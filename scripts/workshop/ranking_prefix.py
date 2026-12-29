"""Check edit prompt sizes or build training activations with a byte reserve."""

import argparse
from pathlib import Path

from nanollm.workshop import ranking_prefix as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menus", required=True)
    parser.add_argument("--view", choices=p.rank.VIEWS, required=True)
    parser.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--record", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--tokens", action="store_true")
    a = parser.parse_args()
    if a.tokens:
        for part in ("train", "test"):
            obs = p.observations(part, a.menus)
            _, groups, _ = p.prepare(obs, part, a.menus, a.view, a.checkpoints)
            print(part, a.view, groups.description, flush=True)
        return
    if not a.cache:
        parser.error("Provide a fresh cache location for this view")
    note = p.prepare_cache(
        a.cache,
        a.menus,
        a.view,
        a.checkpoints,
        guard=a.guard_service,
        reserve=a.reserve_gb,
        verify=a.verify,
    )
    print("training", a.view, p.k.q.fingerprint(note))


if __name__ == "__main__":
    main()
