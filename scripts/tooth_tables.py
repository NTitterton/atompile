"""Verify every policy update and simulation receipt before exporting the tooth study."""

import argparse
from pathlib import Path

from atompile.tooth import build_tables

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/tooth"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/teeth"))
    args = p.parse_args()
    print(build_tables(args.root, args.dest))
