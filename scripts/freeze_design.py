"""Freeze matched nominal supervision, self-play or held-out machine briefs."""

import argparse
from pathlib import Path

from nanollm.posttrain.briefs import CONFIG, freeze

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="+", choices=["gear", "bearing"])
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--dest", type=Path, default=Path(".local/trial"))
    p.add_argument(
        "--roles",
        choices=["train", "validation", "play", "test"],
        nargs="+",
        default=["train", "validation", "play"],
    )
    args = p.parse_args()
    for role in args.roles:
        freeze(role, args.tasks, args.dest, args.config)
