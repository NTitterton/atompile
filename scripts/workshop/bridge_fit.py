"""Train the GPT-OSS-120B players on the registered bridge interactions."""

import argparse
from pathlib import Path

from nanollm.workshop import bridge_fit as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--score-reserve-gb", type=float, default=10)
    parser.add_argument("--guard", action="store_true")
    args = parser.parse_args()
    run.train(
        args.output,
        args.scores,
        args.study,
        args.tokens,
        args.checkpoints,
        reserve=args.reserve_gb,
        raw_reserve=args.score_reserve_gb,
        guard=args.guard,
    )


if __name__ == "__main__":
    main()
