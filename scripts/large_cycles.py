"""Run and audit the two-by-two tooth interventions on the largest pair."""

import argparse
from pathlib import Path

from nanollm.gears import large

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/large.json"))
    p.add_argument("--root", type=Path, default=Path("runs/large-cycles"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    signature, rows = large.collect(a.root, large.read(a.config), a.workers, verify=a.verify)
    print(len(rows), signature, sum(r["metrics"]["steps"] for r in rows))
