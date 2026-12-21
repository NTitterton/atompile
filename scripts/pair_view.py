"""Build a local element-pair explorer from the verified reports. No external assets."""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import element_pairs as pairs
import prompt_pairs

from atompile.fetch import digest

TEMPLATE = Path(__file__).with_suffix(".html")
TAGS = ["fit", "validation", "test"]


def varint(buf, n):
    if not 0 <= n < 2**31:
        raise ValueError("Unexpected bin count")
    while n >= 128:
        buf.append((n % 128) + 128)
        n >>= 7
    buf.append(n)


def pack(buf, role, source, task, histograms):
    """One sparse eight-bin histogram per recorded measurement category."""
    buf.extend([role, source])
    if role >= 5:
        buf.append(task)
    if len(histograms) != (3 if role < 4 else 1):
        raise ValueError("Missing measurement")
    for i, counts in enumerate(histograms):
        if len(counts) != 8 or min(counts) < 0:
            raise ValueError("Bad bin counts")
        if i and counts == histograms[0]:
            buf.extend([0, 1])
            continue
        mask = sum(1 << j for j, k in enumerate(counts) if k)
        # A zero secondary mask is followed by 0 (empty) or 1 (same as all).
        if i and not mask:
            buf.extend([0, 0])
        else:
            if not mask:
                raise ValueError("Empty pair row")
            buf.append(mask)
            for k in counts:
                if k:
                    varint(buf, k)


def payload(folder):
    a = json.loads((folder / pairs.INFO).read_bytes())
    q = json.loads((folder / prompt_pairs.REPORT).read_bytes())
    if (
        a["spec"]["parent"] != q["parent"]
        or digest(folder / prompt_pairs.TABLE) != q["sha256"]
        or tuple(a["cutoffs_angstrom"]) != pairs.RADII
    ):
        raise ValueError("Different prompts, frames or distances")
    with (folder / "science-sources.csv").open(newline="") as f:
        sources = sorted(r["source"] for r in csv.DictReader(f) if int(r["frames"]))
    tasks = sorted({k for row in q["tasks"].values() for k in row})
    if len(sources) != 60 or len(tasks) != 9 or len(a["elements"]) != 102:
        raise ValueError("Unexpected source set")
    cells = defaultdict(bytearray)
    for role, src, u, v, *values in pairs.records(folder):
        seq = list(map(int, values[:24]))
        if role == "fit":
            pack(cells[f"{u}-{v}"], 4, 255, None, [seq[:8]])
        else:
            pack(
                cells[f"{u}-{v}"],
                pairs.SPLITS.index(role),
                sources.index(src),
                None,
                [seq[:8], seq[8:16], seq[16:24]],
            )
    with gzip.open(folder / prompt_pairs.TABLE, "rt", encoding="utf8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for role, src, task, u, v, *fields in r:
            pack(
                cells[f"{u}-{v}"],
                5 + TAGS.index(role),
                sources.index(src),
                tasks.index(task),
                [list(map(int, fields))],
            )
    counts = [a["totals"].get(k, {}).get("frames") for k in (*pairs.SPLITS, "fit")]
    counts.extend(q["counts"][k]["questions"] for k in TAGS)
    train = a["totals"]["train"]
    return dict(
        elements=a["elements"],
        sources=sources,
        tasks=tasks,
        radii=list(pairs.RADII),
        totals=counts + [sum(counts[:4]), train["force"], train["first"]],
        pairs={k: base64.b64encode(buf).decode("ascii") for k, buf in sorted(cells.items())},
        input=[a["sha256"], q["sha256"]],
    )


def build(folder):
    data = payload(folder)
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    template = TEMPLATE.read_text()
    if template.count("@@DATA@@") != 1:
        raise ValueError("Wrong template")
    return template.replace("@@DATA@@", raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("examples/data/pairs.html"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    html = build(a.folder)
    if a.check:
        if a.out.read_text() != html:
            raise ValueError("Different viewer")
    else:
        a.out.write_text(html)
    print(a.out, len(html))
