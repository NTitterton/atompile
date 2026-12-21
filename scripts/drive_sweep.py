"""Generate the independent free-rotor cases for every eligible placement."""

import argparse

from nanollm.gears.moving import export
from nanollm.gears.parts import Mesh
from nanollm.gears.surface import CLOCKS, LOW, Grid

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("meshes", choices=sorted(LOW), nargs="+")
    p.add_argument("--clocks", nargs="+", type=int, choices=CLOCKS, default=CLOCKS)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reserve-gb", type=int, default=20)
    args = p.parse_args()
    if args.reserve_gb < 1:
        p.error("Reserve space must be positive")
    for pair in args.meshes:
        for clock in args.clocks:
            print(
                export(
                    Grid(Mesh.parse(pair), clock),
                    workers=args.workers,
                    reserve=args.reserve_gb * 10**9,
                ),
                flush=True,
            )
