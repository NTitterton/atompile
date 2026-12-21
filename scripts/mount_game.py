"""Refine mounts with a challenger choosing difficult operating conditions."""

import argparse
from pathlib import Path

from nanollm.gears import mount_game as game

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("develop", "test", "all"))
    p.add_argument("--config", type=Path, default=Path("configs/mount-game.json"))
    p.add_argument("--prior", type=Path, default=Path("runs/tooth"))
    p.add_argument("--out", type=Path, default=Path("runs/mount-game"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    game.run(a.out, a.prior, game.read(a.config), a.workers, a.stage)
