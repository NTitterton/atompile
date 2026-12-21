"""Measure isolated-system residuals and verify ANI order against pinned Parquet inputs."""

import argparse
from pathlib import Path

from atompile import quality

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=Path("artifacts/inventory"))
    p.add_argument("--root", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--cache", type=Path, default=Path(".local/pile/raw"))
    p.add_argument("--overlap", type=Path, default=Path("artifacts/atompile/overlap"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/quality"))
    a = p.parse_args()
    result = quality.build(a.inventory, a.root, a.cache, a.overlap, a.dest)
    print(result["order"])
