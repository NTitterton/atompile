"""Pair PM6 vibrational and B3LYP electronic measurements across different files."""

import argparse
from pathlib import Path

from atompile.methods import link

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--work", type=Path, default=Path(".local/pile/built"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/method-pairs"))
    p.add_argument("--first", type=int)
    a = p.parse_args()
    print(link(a.data, a.work, a.dest, first=a.first))
