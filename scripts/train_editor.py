"""Train the independent five-call editor on the three machine families."""

import argparse
from pathlib import Path

from nanollm.search.trial import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/edits.json"))
    parser.add_argument("--data", type=Path, default=Path(".local/trial"))
    parser.add_argument("--output", type=Path, default=Path("runs/editor"))
    args = parser.parse_args()
    train(args.config, args.data, args.output)
