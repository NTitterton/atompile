"""Refresh a standalone periodic table from the measured counts for a single snapshot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from atompile.fetch import digest
from atompile.records import SYMBOLS

TEMPLATE = Path(__file__).resolve().parents[1] / "examples/data/elements.html"
OPEN = '<script id="element-data" type="application/json">'
FIELDS = (
    "frames",
    "geometries",
    "sites",
    "sites_with_forces",
    "fit_geometries",
    "sites_in_fit_geometries",
)


def payload(folder, stream):
    elements = json.loads((folder / "elements.json").read_bytes())
    stream = json.loads(stream.read_bytes())
    file = folder / "elements.csv"
    if elements["snapshot"] != stream["snapshot"] or digest(file) != elements["csv"]:
        raise ValueError("Counts belong to different releases")
    with file.open(newline="") as f:
        by_z = {}
        for row in csv.DictReader(f):
            num = int(row["Z"])
            if num in by_z or not 1 <= num < len(SYMBOLS) or SYMBOLS[num] != row["element"]:
                raise ValueError("Incorrect periodic table index")
            by_z[num] = row
    total = elements["all"]["totals"]
    fit = elements["fit"]
    totals = dict(
        frames=total["frames"],
        geometries=stream["totals"]["distinct"],
        sites=total["sites"],
        sites_with_forces=total["force_sites"],
        fit_geometries=fit["geometries"],
        sites_in_fit_geometries=fit["sites"],
    )
    rows = []
    for i, name in enumerate(SYMBOLS[1:], 1):
        row = by_z.get(i)
        counts = {key: int(row[key]) if row else 0 for key in ("sources", *FIELDS)}
        if min(counts.values()) < 0 or any(counts[key] > totals[key] for key in FIELDS):
            raise ValueError("Impossible element count")
        rows.append(dict(Z=i, element=name, **counts))
    for key in ("sites", "sites_with_forces", "sites_in_fit_geometries"):
        if sum(r[key] for r in rows) != totals[key]:
            raise ValueError("Atom positions do not sum to the recorded total")
    return dict(snapshot=elements["snapshot"], rows=rows, totals=totals)


def render(folder, stream):
    before, content = TEMPLATE.read_text().split(OPEN)
    _, tail = content.split("</script>", 1)
    data = payload(folder, stream)
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return before + OPEN + text + "</script>" + tail


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("--stream", type=Path, default=Path("reports/frame-stream.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(a.reports, a.stream))
