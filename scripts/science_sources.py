"""Verify the per-source contributions of an AtomPile release offline."""

import argparse
from pathlib import Path

from atompile import usage

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256")
    args = p.parse_args()
    r = usage.verify(args.snapshot, args.sha256)
    for k in (
        "aligned",
        "placement_fitting",
        "force_fitting",
        "fitting",
        "fit_by_stage",
        "boundaries",
    ):
        print(k, r[k])
