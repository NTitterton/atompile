"""Run the locked large-pair follow-up or check its complete continuous records."""

import argparse
from pathlib import Path

from nanollm.gears import long_drive

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=long_drive.ROOT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    _, records = long_drive.collect(a.root, a.workers, a.verify)
    print(sum((x["result"]["whole"] or {}).get("steps", 0) for x in records.values()), "steps")
