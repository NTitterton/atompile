"""Assemble and validate the complete nearest element-pair inventory."""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import element_pairs as pairs
import separations as s

from atompile.fetch import atomic_json, digest
from atompile.records import SYMBOLS


def read(path):
    return json.loads(path.read_bytes())


def expected(folder):
    e = read(folder / "elements.json")
    frames = read(folder / "frame-stream.json")
    sample = read(folder / "separation-checks.json")
    if frames["snapshot"] != e["snapshot"] or sample["spec"] != s.pin(
        SimpleNamespace(sha256=e["snapshot"])
    ):
        raise ValueError("Changed source or verification inputs")
    individual = {}
    with (folder / "label-coverage.csv").open(newline="") as file:
        for r in csv.DictReader(file):
            f, src = r["split"], r["source"]
            x = individual.setdefault(f, defaultdict(Counter))
            x[src].update(
                frames=int(r["frames"]),
                force=int(r["frames"]) if "F" in r["labels"] else 0,
                first=int(r["first"]),
                source_first=int(r["first_within_source"]),
            )
    limits = {}
    totals = {}
    for part, rec in frames["splits"].items():
        v = rec["totals"]
        totals[part] = dict(
            frames=v["frames"],
            sites=v["atoms"],
            force=v["forces"],
            first=v["distinct"],
            source_first=v["first_within_source"],
        )
        if {k: x["frames"] for k, x in individual[part].items()} != rec["sources"]:
            raise ValueError("Different source counts")
        limits[part] = e["splits"][part]["frames"]
    totals["fit"] = dict(
        frames=e["fit"]["geometries"], sites=e["fit"]["sites"], force=0, first=0, source_first=0
    )
    individual["fit"] = {"fitting": totals["fit"]}
    limits["fit"] = e["fit"]["frames"]
    return sample["spec"], totals, individual, limits, list(e["all"]["frames"])


def describe(rows, individual, limits):
    frequencies = defaultdict(Counter)
    eligible = defaultdict(Counter)
    tally = defaultdict(Counter)
    seen = defaultdict(set)
    zs = {k: i for i, k in enumerate(SYMBOLS)}
    n = 0
    for split, source, a, b, *cells in rows:
        n += 1
        if (
            len(cells) != len(pairs.FIELDS) * 8
            or source not in individual[split]
            or zs[a] > zs[b]
            or zs[a] < 1
            or (source, a, b) in seen[split]
        ):
            raise ValueError("Duplicate or invalid source / element row")
        seen[split].add((source, a, b))
        entries = list(map(int, cells))
        frame, force, first, local = [entries[i : i + 8] for i in range(0, len(entries), 8)]
        if min(entries) < 0 or not all(
            f <= m and x <= y <= m for m, f, x, y in zip(frame, force, first, local, strict=True)
        ):
            raise ValueError("Invalid label or repeat counts")
        total = sum(frame)
        if not total:
            raise ValueError("Empty pair row")
        for k, c in enumerate(pairs.FIELDS):
            if sum(entries[8 * k : 8 * k + 8]) > individual[split][source][c]:
                raise ValueError("More pair observations than eligible frames")
        eligible[split][a, b] += total
        if eligible[split][a, b] > min(limits[split][a], limits[split][b]):
            raise ValueError("Pair count exceeds total element availability")
        scopes = [split] if split == "fit" else [split, "all"]
        for scope in scopes:
            tally[scope].update(
                cells=1,
                eligible=total,
                closest=frame[0],
                within_2=sum(frame[:4]),
                within_4=total - frame[-1],
            )
            frequencies[scope][a, b] += sum(frame[:4])
    if set(seen) != set(individual):
        raise ValueError("Missing partitions")
    return dict(
        rows=n,
        counts={
            k: dict(
                **tally[k],
                pairs=len(freq),
                represented_at_2=sum(n > 0 for n in freq.values()),
                thousand_at_2=sum(n >= 1000 for n in freq.values()),
            )
            for k, freq in sorted(frequencies.items())
        },
    )


def load_parts(path, plan, totals):
    for part in s.SPLITS:
        info = s.check(path, part, plan)
        if info["totals"] != totals[part]:
            raise ValueError(f"Unexpected scan totals for {part}")
        with gzip.open(path / f"{part}.csv.gz", "rt", newline="") as stream:
            rows = csv.reader(stream)
            if tuple(next(rows)) != s.HEADER:
                raise ValueError("Bad pair table header")
            count = 0
            for row in rows:
                if row[0] != part:
                    raise ValueError("Different split")
                yield row
                count += 1
            if count != info["rows"]:
                raise ValueError("Missing rows")


def replay(path, folder):
    spec, totals, indiv, limits, elements = expected(folder)
    rec = read(path / pairs.INFO)
    if rec != {
        **describe(pairs.records(path), indiv, limits),
        "spec": spec,
        "totals": totals,
        "sha256": digest(path / pairs.TABLE),
        "columns": list(s.HEADER),
        "elements": elements,
        "cutoffs_angstrom": list(pairs.RADII),
    }:
        raise ValueError("Input audit or count mismatch")
    return rec


def run(a):
    spec, totals, indiv, limits, elements = expected(a.audit)
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / pairs.TABLE
    tmp = target.with_suffix(".partial")
    with (
        tmp.open("wb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as zipped,
    ):
        source = load_parts(a.runs, spec, totals)

        def stream():
            for i, rows in enumerate(iter(lambda: list(itertools.islice(source, 8192)), [])):
                block = s.encode(rows)
                yield from rows
                zipped.write(block if not i else block.partition(b"\n")[2])

        result = describe(stream(), indiv, limits)
    tmp.replace(target)
    atomic_json(
        a.out / pairs.INFO,
        dict(
            **result,
            spec=spec,
            totals=totals,
            sha256=digest(target),
            columns=list(s.HEADER),
            elements=elements,
            cutoffs_angstrom=list(pairs.RADII),
        ),
    )
    print(result["rows"], "groups", result["counts"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--runs", type=Path, default=Path("runs/separations"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        print(replay(args.out, args.audit)["counts"])
    else:
        run(args)
