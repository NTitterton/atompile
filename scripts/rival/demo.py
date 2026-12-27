"""Ask an exported tester to pick a disturbance, then simulate a policy's proposed repair."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.rival import checkpoint, game, program


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cfg = game.settings()["training"]
    cli.add_argument("--policies", type=Path, default=Path("artifacts/experiments/rival-policies"))
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--seed", type=int, choices=cfg["seeds"], default=cfg["seeds"][0])
    cli.add_argument("--arm", choices=cfg["arms"], default="league")
    cli.add_argument("--opening", type=int, choices=range(len(game.openings())), default=0)
    cli.add_argument("--trial", type=int, default=761593)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    cli.add_argument("--uniform", action="store_true", help="Take the first independent offer")
    cli.add_argument("--prompt", action="store_true")
    a = cli.parse_args()
    if a.trial < 0:
        cli.error("Use a nonnegative installation seed")
    net = checkpoint.Players.open(a.policies, sha256=a.sha256, seed=a.seed, arm=a.arm)
    parent = game.openings()[a.opening]
    offered = game.draw(a.trial, count=cfg["offers"])
    chances = net.offers(parent, offered)
    which = 0 if a.uniform else max(range(len(offered)), key=chances.__getitem__)
    stress = offered[which]
    with ThreadPoolExecutor(a.workers) as pool:
        before = game.matches(pool, [parent], [stress], cfg)[0]
        if a.prompt:
            print(program.describe(parent, stress, before))
        move = net.pick(parent, stress, before)
        proposal, after = program.rollout(pool, parent, stress, str(move))
    print(
        json.dumps(
            dict(
                slot=which,
                probability=chances[which],
                installation=stress.vector,
                initial=parent.program,
                before=game.report(before),
                edit=str(move),
                proposal=proposal.program,
                after=game.report(after),
                improved=game.grade(after) > game.grade(before),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
