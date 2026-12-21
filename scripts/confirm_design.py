"""Evaluate a newly nominated fixed gear pair on previously unused loads and speeds."""

import argparse
from pathlib import Path

from nanollm.gears import confirmation, mount_game

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/confirmation.json"))
    p.add_argument("--base", type=Path, default=Path("runs/tooth"))
    p.add_argument("--prior", type=Path, default=Path("runs/mount-game"))
    p.add_argument("--out", type=Path, default=Path("runs/confirmation"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    confirmation.run(
        args.base, args.prior, mount_game.read(args.config), args.out, workers=args.workers
    )
