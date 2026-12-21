"""Build per-geometry source comparisons after completing the exact coordinate index."""

import argparse
from pathlib import Path

from atompile import overlap

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=Path("artifacts/inventory"))
    p.add_argument("--root", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--index", type=Path, default=Path("artifacts/atompile/geometry-index"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/overlap"))
    a = p.parse_args()
    summary = overlap.build(a.inventory, a.root, a.index, a.dest)
    print(summary["summary"]["total"])
