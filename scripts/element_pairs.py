"""Look up minimum element-pair distances in AtomPile using the checkout alone."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "reports"
TABLE = "separations.csv.gz"
INFO = "separations.json"
RADII = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
SPLITS = ("train", "validation", "test", "audit")
FIELDS = ("frames", "force", "first", "source_first")
BINS = (*RADII, None)


def records(folder=BASE):
    path = folder / TABLE
    info = json.loads((folder / INFO).read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Distance table differs from its checksum")
    with gzip.open(path, "rt", newline="", encoding="utf8") as f:
        reader = csv.reader(f)
        if next(reader) != info["columns"]:
            raise ValueError("Different column names")
        yield from reader


def count(rows, a, b, radius=2.0, split="train"):
    """Every bin includes its upper endpoint. Return per-source counts."""
    if split not in (*SPLITS, "fit", "all") or radius not in RADII:
        raise ValueError("Unknown split or distance")
    cols = RADII.index(radius) + 1
    output = defaultdict(Counter)
    for row in rows:
        role, source, u, v = row[:4]
        if role != split and not (split == "all" and role in SPLITS):
            continue
        if (u, v) != (a, b) and (u, v) != (b, a):
            continue
        values = list(map(int, row[4:]))
        if len(values) != len(FIELDS) * len(BINS):
            raise ValueError("Missing or surplus bins")
        output[source]["eligible"] += sum(values[: len(BINS)])
        fields = FIELDS[:1] if role == "fit" else FIELDS
        for k, metric in enumerate(fields):
            offset = k * len(BINS)
            output[source][metric] += sum(values[offset : offset + cols])
    return dict(output)


def display(totals, split):
    columns = ["eligible", *(FIELDS[:1] if split == "fit" else FIELDS)]
    for key in [*sorted(totals, key=lambda k: (-totals[k]["frames"], k)), "Total"]:
        row = totals[key] if key != "Total" else Counter()
        if key == "Total":
            for r in totals.values():
                row.update(r)
        yield {"source": key, **{name: row[name] for name in columns}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--split", choices=(*SPLITS, "all", "fit"), default="train")
    p.add_argument(
        "--within", type=float, choices=RADII, default=2.0, help="Maximum separation in angstrom"
    )
    p.add_argument("--reports", type=Path, default=BASE)
    p.add_argument("--csv", action="store_true")
    q = p.parse_args()
    pair = (q.a.capitalize(), q.b.capitalize())
    labels = json.loads((q.reports / INFO).read_bytes())["elements"]
    if not set(pair) <= set(labels):
        p.error("Choose two element symbols in AtomPile")
    counts = count(records(q.reports), *pair, q.within, q.split)
    lines = list(display(counts, q.split))
    if q.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    else:
        print(f"{pair[0]}–{pair[1]} within {q.within:g} Å / {q.split}")
        print("Eligible counts all distances for this pair. Other columns use the cutoff.")
        if q.split == "fit":
            print("Counts are underlying geometries of fitting examples. Prompt contents vary.")
        else:
            print(
                "First counts the global representative. Source_first uses the first in each source."
            )
        layout = "{:<22}" + "{:>14}" * (len(lines[0]) - 1)
        print(layout.format(*lines[0]))
        for item in lines:
            print(layout.format(*(v if k == "source" else f"{v:,}" for k, v in item.items())))
