"""Repeat a rigid installation with passive radial travel on the follower shaft."""

import argparse
from pathlib import Path

from nanollm.transmission import radial_panel as study

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stop", type=int, help="Bound a partial measurement run")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    proof, prior, designs = study.setup()
    data, sha = study.collect(
        args.root, proof, prior, designs, workers=0 if args.verify else args.workers, stop=args.stop
    )
    print(len(data), sha)
