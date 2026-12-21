"""Test the locked speed game against new loads, then check time step and duration."""

import argparse
from pathlib import Path

from nanollm.gears import mount_game, speed_test

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("configs/speed.json"))
    p.add_argument("--search", type=Path, default=Path("configs/speed-search.json"))
    p.add_argument("--plan", type=Path, default=Path("configs/speed-test.json"))
    p.add_argument("--root", type=Path, default=Path("runs/speed"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    description, identity, _ = speed_test.run(
        a.root,
        mount_game.read(a.study),
        mount_game.read(a.search),
        mount_game.read(a.plan),
        a.workers,
        verify=a.verify,
    )
    print(identity, description["choices"])
