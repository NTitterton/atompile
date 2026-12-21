"""Build downloadable surfaces and load cases from complete gear scans."""

import argparse
from pathlib import Path

from nanollm.gears.bank import GEARS, export, ready
from nanollm.gears.parts import Mesh
from nanollm.gears.surface import CLOCKS, Grid

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("artifacts/atompile/gears"))
    p.add_argument("--clocks", nargs="+", type=int, default=CLOCKS)
    p.add_argument("--present", action="store_true")
    args = p.parse_args()
    for clock in args.clocks:
        for pairs in GEARS.values():
            for pair in pairs:
                if args.present and not ready(pair, clock):
                    continue
                done = export(Grid(Mesh.parse(pair), clock), args.output)
                print(
                    done["key"],
                    done["configurations"],
                    done["placements"],
                    done["loads"],
                    flush=True,
                )
