"""Construct a versioned grid of energies and contact forces on Moore's original CAD parts."""

import argparse
import time

import numpy as np

from nanollm.gears.parts import Mesh
from nanollm.gears.surface import CLOCKS, LOW, ROOT, Grid

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("meshes", nargs="+", choices=sorted(LOW))
    p.add_argument("--clocks", nargs="+", type=int, default=CLOCKS)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    for clock in args.clocks:
        for pair in args.meshes:
            grid = Grid(Mesh.parse(pair), clock)
            t = time.monotonic()
            completed = 0
            count = int(np.prod(grid.shape[:-1]))
            for i, new in enumerate(grid.evaluate(ROOT, args.workers), 1):
                completed += new
                if i % 5 == 0:
                    print(
                        f"{grid.key} {i}/{len(grid.span)}. {count * completed:,} new poses in {time.monotonic() - t:.1f}s.",
                        flush=True,
                    )
