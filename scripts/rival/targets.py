"""Replay teacher commands on the original rollout computers before any comparison."""

import argparse
from pathlib import Path

from nanollm.rival import game, targets
from nanollm.workshop import examples


def main():
    cfg = targets.settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=game.RUNS)
    p.add_argument("--seeds", type=int, nargs="+", choices=cfg["seeds"], default=cfg["seeds"])
    p.add_argument("--arms", nargs="+", choices=cfg["arms"], default=cfg["arms"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--rounds", type=int)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    units = [v for v in examples.units() if v[0] in args.seeds and v[1] in args.arms]
    targets.run(
        args.root,
        units,
        args.workers,
        verify=args.verify,
        reserve=args.reserve_gb,
        limit=args.rounds,
    )


if __name__ == "__main__":
    main()
