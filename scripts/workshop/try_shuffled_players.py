"""Compare either role across three option lists on saved or fresh drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import permutation_release as layout


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("artifacts/experiments/shuffled-players"))
    p.add_argument("--model-sha256")
    p.add_argument("--policy", choices=layout.api.POLICIES, default="mixed-league")
    p.add_argument("--view", choices=layout.r.VIEWS, default="shuffled")
    p.add_argument("--seed", type=int, choices=layout.p.SEEDS)
    p.add_argument("--role", choices=layout.p.ROLES, default="designer")
    p.add_argument("--index", type=int)
    p.add_argument("--drawing", help="16 positions with one X and one later Y")
    p.add_argument("--live", action="store_true", help="Run a fresh GPU forward pass")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--guard-service", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.drawing is None:
            if a.index is None:
                a.index = 0
            layout.api.group(a.index, a.view)
        elif a.index is not None or not a.live:
            p.error("Supply --drawing with --live and omit --index")
        else:
            layout.p.d.holes(a.drawing)
        layout.api.required(a.policy, a.seed, a.role)
        if not a.live:
            if a.checkpoints or a.guard_service:
                p.error("GPU options require --live")
            result = layout.recorded(
                a.folder, a.index, a.policy, a.seed, role=a.role, view=a.view, sha256=a.model_sha256
            )
        else:
            from nanollm.workshop import permutation_duel

            ck = a.checkpoints or permutation_duel.run.backbone.CHECKPOINTS
            result = permutation_duel.predict(
                a.folder,
                ck,
                drawing=a.drawing,
                view=a.view,
                role=a.role,
                i=a.index,
                policy=a.policy,
                seed=a.seed,
                sha256=a.model_sha256,
                guard=a.guard_service,
            )
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(
        json.dumps(dict(mode="live" if a.live else "stored", **result), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
