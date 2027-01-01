"""Find the same working starts at neighbouring placements of a prepared gear pair."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path

SCORES = Path(__file__).resolve().parents[2] / "reports/axial-search.json"
PIN = "00ba9925bd65a7b0114e9ee60ef46e7273b5a529f3992e5e50caaa0ac7f17966"
SPANS = tuple(i / 4 for i in range(314, 323))
OFFSETS = (-8, -7, -5.75, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 5.75, 7, 8)
PLACES = tuple(product(SPANS, OFFSETS))
STARTS = tuple(product(range(0, 16, 2), ("cold_forward", "cold_reverse")))
# Differences in angstroms, not indices. Several adjacent axial offsets differ by
# 0.75 or 1.25 A. Those pairs do not measure a 1 A perturbation.
STEPS = {
    "span +0.25": ((0, 0), (0.25, 0)),
    "axial +1": ((0, 0), (0, 1)),
    "span +/-0.25": ((0, 0), (-0.25, 0), (0.25, 0)),
    "axial +/-1": ((0, 0), (0, -1), (0, 1)),
    "four corners": ((0, 0), (0.25, 0), (0, 1), (0.25, 1)),
}


def read(path=SCORES):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Expected the published calibration table")
    doc = json.loads(raw)
    return check(doc)


def check(doc):
    """Read only the even, nominal, 5 fs pass sets from the pinned calibration."""
    grid = {}
    for item in doc["ranking"]:
        key = (item["span_A"], item["axial_A"])
        if key not in PLACES or key in grid:
            raise ValueError("Unexpected placement")
        good = frozenset(map(tuple, item["passed"]))
        both = [j for j in range(0, 16, 2) if sum(a == j for a, _ in good) == 2]
        if (
            not good.issubset(STARTS)
            or item["passes"] != len(good)
            or len(good) != len(item["passed"])
            or item["attempts"] != len(STARTS)
            or item["both"] != both
        ):
            raise ValueError("Unexpected position, direction or pass count")
        grid[key] = good
    if len(grid) != len(PLACES) or doc["launches"] != len(STARTS) * len(PLACES):
        raise ValueError("Incomplete placement grid")
    return grid


def neighbours(grid, steps):
    """Use only fully observed groups, including ones with no successful starts."""
    for span, axial in PLACES:
        keys = [(span + dx, axial + dz) for dx, dz in steps]
        if all(k in grid for k in keys):
            common = set.intersection(*(set(grid[k]) for k in keys))
            yield (span, axial), common


def records(grid):
    """A missing comparison stays blank. Zero means the complete group was observed."""
    audits = {name: dict(neighbours(grid, steps)) for name, steps in STEPS.items()}
    for key, start in product(PLACES, STARTS):
        yield {
            "span_A": key[0],
            "axial_A": key[1],
            "position": start[0],
            "direction": start[1],
            "passes": int(start in grid[key]),
            **{name: int(start in a[key]) if key in a else "" for name, a in audits.items()},
        }


def names(starts):
    return (
        " ".join(str(i) + ("F" if d == "cold_forward" else "R") for i, d in sorted(starts))
        or "none"
    )


def display(grid, selected=None):
    print("Even positions on Move 42, 5 fs, all three intervals. F forward, R reverse.")
    if selected is not None:
        print(f"At {selected[0]:g} A between shafts and {selected[1]:g} A along them")
        print("Passes:             ", names(grid[selected]))
        for label, steps in STEPS.items():
            common = dict(neighbours(grid, steps)).get(selected)
            print(f"{label:20}", "unmeasured" if common is None else names(common))
        return
    print(
        "Counts of signed passes out of 16. Centre distances in columns, axial offsets in rows (A)."
    )
    print("     ", "".join(f"{d:7g}" for d in SPANS))
    for z in reversed(OFFSETS):
        print(f"{z:5g}", "".join(f"{len(grid[d, z]):7}" for d in SPANS))
    print("Matched starts             Groups   With a shared pass   Shared passes")
    for label, steps in STEPS.items():
        groups = [hits for _, hits in neighbours(grid, steps)]
        print(f"{label:24} {len(groups):8} {sum(map(bool, groups)):20} {sum(map(len, groups)):15}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group()
    a.add_argument(
        "--at",
        type=float,
        nargs=2,
        metavar=("SPAN", "AXIAL"),
        help="inspect one measured placement in angstroms",
    )
    a.add_argument("--csv", action="store_true", help="write one row for each signed start")
    args = p.parse_args()
    if args.at and (not all(map(math.isfinite, args.at)) or tuple(args.at) not in PLACES):
        p.error("choose a measured span and signed axial displacement")
    grid = read()
    if args.csv:
        rows = records(grid)
        first = next(rows)
        writer = csv.DictWriter(sys.stdout, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    else:
        display(grid, tuple(args.at) if args.at else None)


if __name__ == "__main__":
    main()
