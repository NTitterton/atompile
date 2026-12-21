"""Play a matched population game and select three machines on development conditions."""

import argparse
from pathlib import Path

from nanollm.gears import mount_game, speed_search

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("configs/speed.json"))
    p.add_argument("--plan", type=Path, default=Path("configs/speed-search.json"))
    p.add_argument("--output", type=Path, default=Path("runs/speed/search"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--arms", nargs="+", choices=["expanded", "standard", "fixed"])
    a = p.parse_args()
    print(
        speed_search.run(
            a.output,
            mount_game.read(a.study),
            mount_game.read(a.plan),
            a.workers,
            verify=a.verify,
            arms=a.arms,
        )
    )
