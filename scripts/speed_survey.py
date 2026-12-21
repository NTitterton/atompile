"""Run the two one-rotor replacement screens with matched conditions."""

import argparse
from pathlib import Path

from nanollm.gears import mount_game, speed

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/speed/survey"))
    p.add_argument("--plan", type=Path, default=Path("configs/speed.json"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    rank = speed.survey(args.output, mount_game.read(args.plan), args.workers, verify=args.verify)
    print("Starting point", rank["scores"][0])
    print("Highest credit", max(rank["scores"], key=lambda r: r["credit"]))
