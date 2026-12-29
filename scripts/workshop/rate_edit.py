"""Choose one physical carbon edit from a recorded example or a new observation."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from nanollm.posttrain import backbone
from nanollm.workshop import ranking_package as pkg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=pkg.STAGE)
    p.add_argument("--model-sha256")
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--view", choices=pkg.c.rank.VIEWS, default="plain")
    p.add_argument("--policy", choices=("base", *pkg.c.prior.LEARNED), default="league")
    p.add_argument("--seed", type=int, choices=pkg.r.seeds())
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--index", type=int, default=0)
    mode.add_argument(
        "--input",
        type=Path,
        help="New public observation JSON. Requires the GPU and local checkpoint.",
    )
    a = p.parse_args()
    if a.policy == "base" and a.seed is not None:
        p.error("No seed for the frozen base")
    seed = a.seed if a.policy == "base" else a.seed or pkg.r.seeds()[0]
    with redirect_stdout(sys.stderr):
        if a.input is None:
            pkg.verify(a.folder, a.model_sha256)
            doc = pkg.k.read(a.folder / "choices.json")
            obs = pkg.observations(a.folder, doc)
            answer = pkg.player.recorded(
                obs, doc, pkg.logits(a.folder, a.view), a.view, a.policy, seed, i=a.index
            )
        else:
            if a.input.stat().st_size > 65536:
                p.error("Expected one small JSON observation")
            answer = pkg.player.predict(
                pkg.k.read(a.input),
                a.view,
                a.policy,
                seed,
                a.folder,
                a.checkpoints,
                sha256=a.model_sha256,
                guard=a.guard_service,
            )
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
