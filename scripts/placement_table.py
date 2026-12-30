"""Extract the full scalar observation grid for one drive from AtomPile Machines.

The clipping of a public chart or rounding of a predicted probability must never
change an evaluation. Keep the measured values, not policy predictions or labels.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm import demo
from nanollm.gears.kinetic import SHAPE, Motions

SOURCES = {
    "S8-S16-k0.parquet": "108b64e0bc26218cccda18ee3c1004881e5f226ef408e395ec50952f51f43d2e",
    "S8-S16-k1.parquet": "a92da39a28ba630a5bd7b5f9cbaa737fb340b4b022538ca1dcf803bb440db65a",
    "S8-S16-k3.parquet": "606ba2974600a219514665cbb5d251e77b1b1f2d008ac8b412b6d29eea8e1281",
}


def read(machine):
    root = machine.resolve() / "data/gear_moving"
    for name, sha in SOURCES.items():
        if digest(root / "train" / name) != sha:
            raise ValueError(f"Different AtomPile trajectory file {name}")
    start = Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        demo.inputs(work, demo.DRIVE_PREVIEW.parents[2])
        try:
            os.chdir(work)
            table = Motions.read("S8-S16", root)
        finally:
            os.chdir(start)
    if SHAPE != (3, 25, 13, 6, 2) or any(
        x.shape != SHAPE or x.dtype.hasobject for x in table.values.values()
    ):
        raise ValueError("Unexpected motion grid")
    return table.values


def compare(source, path):
    with np.load(path, allow_pickle=False) as rows:
        if len(rows.files) != len(source) or set(rows.files) != set(source):
            raise ValueError("Different motion columns")
        for name, expected in source.items():
            actual = rows[name]
            if expected.dtype != actual.dtype or not np.array_equal(
                actual, expected, equal_nan=True
            ):
                raise ValueError(f"Different observation in {name}")
    print(
        path,
        len(source),
        "fields",
        int(np.prod(SHAPE)),
        "observations",
        path.stat().st_size,
        digest(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machines", type=Path, help="Unpacked Machines or full AtomPile directory")
    parser.add_argument("--write", type=Path, help="Write a new extract, then check each scalar")
    a = parser.parse_args()
    source = read(a.machines)
    target = a.write or demo.DRIVE_PREVIEW.with_name("placement.npz")
    if a.write:
        with target.open("xb") as f:
            np.savez_compressed(f, **source)
    compare(source, target)


if __name__ == "__main__":
    main()
