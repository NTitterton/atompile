"""Which separations can be read or reconstructed from the text of actual model inputs?"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from atompile.fetch import atomic_json, digest
from atompile.records import SYMBOLS
from atompile.snapshot import Snapshot

TABLE = "prompt-pairs.csv.gz"
REPORT = "prompt-pairs.json"
BINS = ("0_5", "1", "1_5", "2", "2_5", "3", "4", "far")
EDGES = [i * i for i in [500, 1000, 1500, 2000, 2500, 3000, 4000]]
INDEX = {x: i for i, x in enumerate(SYMBOLS) if i}
ENERGY = "A first  B second"


def units(v):
    """All delivered coordinates and radii have precision of at most .001 Å."""
    milli = float(v) * 1000
    if abs(milli - round(milli)) > 1e-5:
        raise ValueError("Too many decimal places")
    return round(milli)


def edges(task, prompt):
    """Emit values in squared milliangstrom. Only connect sites in a common view."""
    lines = prompt.splitlines()
    if lines[-1] != "Return one letter.":
        raise ValueError("Unknown prompt format")

    def xyz(line):
        name, x, y, z = line.split()
        return name, tuple(map(units, (x, y, z)))

    def inside(rows):
        for (a, x), (b, y) in combinations(rows, 2):
            if "?" not in (a, b):
                yield a, b, sum((u - v) ** 2 for u, v in zip(x, y, strict=True))

    if task == "energy":
        if lines[1] != "A" or lines[-2] != ENERGY:
            raise ValueError("Wrong configuration comparison")
        cut = lines.index("B")
        for part in (lines[2:cut], lines[cut + 1 : -2]):
            # Use displayed positions. Do not add new sites via lattice translations.
            yield from inside([xyz(s) for s in part if not s.startswith("Cell ")])
        return
    if task == "density":
        options = lines[1].split("  ")
        if len(options) != 2:
            raise ValueError("Expected two pairs")
        for line in options:
            _, pair, _, distance, _ = line.split()
            a, b = pair.split("–")
            yield a, b, units(distance) ** 2
        return
    if task in ("phonon", "population"):
        if task == "phonon":
            center, env = lines[0].rsplit("First ", 1)[1].split(" site has neighbors in Å of ")
            blocks = [(center, env.removesuffix(".").replace(", ", " "))]
        else:
            blocks = [line[2:].split(" near ") for line in lines[1].split("  ")]
            if len(blocks) != 2:
                raise ValueError("Expected two local charge environments")
        for center, env in blocks:
            tokens = env.split()
            for name, d in zip(tokens[::2], tokens[1::2], strict=True):
                yield center, name, units(d) ** 2
        return
    if task == "force_local":
        center = lines[0].split(" on ")[1].split()[0]
        rows = []
        for line in lines[3:-2]:
            name, x, y, z, d = line.split()
            rows.append((name, tuple(map(int, (x, y, z)))))
            yield center, name, int(d) ** 2
        yield from inside(rows)
        return
    if task in ("species", "angle", "shell", "force"):
        if task == "species":
            center = "?"
        else:
            pattern = {
                "angle": r" at (\w+)\?",
                "force": r" on (\w+) at the origin",
                "shell": r" of (\w+) at the origin",
            }[task]
            center = re.search(pattern, lines[0]).group(1)
        yield from inside([(center, (0, 0, 0)), *map(xyz, lines[2:-2])])
        return
    raise ValueError("Unknown science task")


def minima(task, prompt):
    pairs = {}
    for a, b, d in edges(task, prompt):
        if a not in INDEX or b not in INDEX or d < 0:
            raise ValueError("Unknown atom or distance")
        key = (a, b) if INDEX[a] <= INDEX[b] else (b, a)
        pairs[key] = min(d, pairs.get(key, d))
    return {k: bisect_left(EDGES, v) for k, v in pairs.items()}


def inputs(data):
    seen = set()
    for name in ("science_examples", "force_local"):
        for role in data.counts[name]:
            split = "fit" if role in ("train", "play") else role
            if split not in ("fit", "validation", "test"):
                raise ValueError("Unknown role")
            cols = ["id", "source", "task", "prompt"]
            for b in data.batches(name, role, columns=cols, batch_size=1024):
                for q in b.to_pylist():
                    if q["id"] in seen or (q["task"] == "force_local") != (name == "force_local"):
                        raise ValueError("Repeated or mislabeled prompt")
                    seen.add(q["id"])
                    yield split, q


def counts(data, audit):
    cells = defaultdict(Counter)
    tasks = defaultdict(Counter)
    sizes = defaultdict(Counter)
    frequencies = defaultdict(Counter)
    sources = defaultdict(Counter)
    rare = []
    for role, q in inputs(data):
        nearest = minima(q["task"], q["prompt"])
        tasks[role][q["task"]] += 1
        sources[q["source"]][role] += 1
        sizes[role].update(
            questions=1,
            with_pairs=int(bool(nearest)),
            within_2=int(any(v <= 3 for v in nearest.values())),
        )
        for (a, b), k in nearest.items():
            cells[role, q["source"], q["task"], a, b][k] += 1
            frequencies[role][a, b] += int(k <= 3)
            if k == 0:
                rare.append(
                    dict(id=q["id"], a=a, b=b, role=role, source=q["source"], task=q["task"])
                )
    with (audit / "science-sources.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if any(
                sources[row["source"]][s] != int(row[k])
                for s, k in [
                    ("fit", "fit_questions"),
                    ("validation", "validation"),
                    ("test", "test"),
                ]
            ):
                raise ValueError("Different model exposure by source")
    return cells, dict(
        tasks=dict(tasks),
        counts=dict(sizes),
        closest=rare,
        coverage={
            s: dict(
                pairs=len(h),
                represented_at_2=sum(x > 0 for x in h.values()),
                thousand_at_2=sum(x >= 1000 for x in h.values()),
            )
            for s, h in frequencies.items()
        },
    )


def write(out, data, audit):
    out.mkdir(parents=True, exist_ok=True)
    result, stats = counts(data, audit)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(("split", "source", "task", "a", "b", *("questions_" + k for k in BINS)))
    for k, v in sorted(result.items()):
        writer.writerow((*k, *(v[i] for i in range(8))))
    with (
        (out / TABLE).open("wb") as f,
        gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0) as gz,
    ):
        gz.write(text.getvalue().encode())
    atomic_json(
        out / REPORT,
        dict(parent=data.sha256, sha256=digest(out / TABLE), cells=len(result), **stats),
    )
    print(stats["counts"])
    print(len(stats["closest"]), stats["coverage"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--audit", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.snapshot.resolve()):
        p.error("Use a separate output folder")
    write(args.out, Snapshot(args.snapshot, sha256=args.sha256), args.audit)
