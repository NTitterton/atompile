"""Train or replay the designer and continuous tester on the CPU."""

import argparse
from pathlib import Path

from nanollm.rival import game, league


def main():
    cfg = game.settings()["training"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=game.RUNS / "training")
    parser.add_argument("--seeds", type=int, nargs="+", choices=cfg["seeds"], default=cfg["seeds"])
    parser.add_argument("--arms", nargs="+", choices=cfg["arms"], default=cfg["arms"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument(
        "--rounds", type=int, help="Stop early for a smoke test or after an interruption"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute every policy step from recorded simulator calls",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Start at the saved supervised weights, allow roundoff on another host",
    )
    args = parser.parse_args()
    league.train(
        args.root,
        args.seeds,
        args.arms,
        args.workers,
        verify=args.verify,
        portable=args.portable,
        reserve=args.reserve_gb,
        limit=args.rounds,
    )


if __name__ == "__main__":
    main()
