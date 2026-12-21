"""Count reduced formulas and element sets in the physical and language splits."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from atompile.fetch import atomic_json
from atompile.lookup import reduced
from atompile.snapshot import Snapshot
from atompile.tasks import SPLITS, split_for

FIELDS = ("frames", "distinct", "sites", "with_forces", "aligned", "placement", "local_force")
PARTS = (*SPLITS, "audit")
DIGITS = str.maketrans("", "", "0123456789")
SELECT = (
    "C",
    "H",
    "CH",
    "CH2",
    "CH3",
    "CH4",
    "C2H",
    "C3H4",
    "Si",
    "SiC",
    "BN",
    "B",
    "Ge",
    "H2O",
    "N",
)
SCAN = ("group", "composition_split", "first", "in_audit", "n_atoms", "has_forces")
FILENAME = "formulas.csv.gz"


def display(group):
    """Keep the release's atomic number order and explicit counts."""
    return group.removeprefix("composition/").replace(",", "")


def system(group):
    """Element identity only. Keep the release order to avoid ambiguous keys."""
    return group.removeprefix("composition/").translate(DIGITS)


def physical(batch, audit, result):
    if any(batch[k].null_count for k in SCAN) or pc.min(batch["n_atoms"]).as_py() <= 0:
        raise ValueError("Missing composition or invalid frame")
    if not pc.all(pc.equal(batch["in_audit"], audit)).as_py():
        raise ValueError("An audit geometry crosses the pool boundary")
    totals = (
        pa.Table.from_batches([batch])
        .group_by(["group", "composition_split"], use_threads=False)
        .aggregate(
            [("n_atoms", "count"), ("first", "sum"), ("n_atoms", "sum"), ("has_forces", "sum")]
        )
    )
    for key, assignment, a, b, c, d in zip(*(v.to_pylist() for v in totals.columns), strict=True):
        part = "audit" if audit else assignment
        if part not in PARTS or (not audit and part == "audit"):
            raise ValueError("Invalid composition split")
        current = result[part].get(key)
        if current is None:
            if not key.startswith("composition/") or split_for(key) != assignment:
                raise ValueError("Changed composition partition")
            result[part][key] = [a, b, c, d, 0, 0, 0]
        else:
            current[0] += a
            current[1] += b
            current[2] += c
            current[3] += d


def questions(batch, part, rows, column):
    if batch["split"].null_count or not pc.all(pc.equal(batch["split"], part)).as_py():
        raise ValueError("Wrong question partition")
    for rec in pc.value_counts(batch["group"]).to_pylist():
        k = rec["values"]
        if k not in rows:
            raise ValueError("Question refers to an absent or reserved composition")
        rows[k][column] += rec["counts"]


def collect(data, chunk=131072):
    rows = {p: {} for p in PARTS}
    for part in ("audit", "pool"):
        for batch in data.batches("geometry_index", part, columns=list(SCAN), batch_size=chunk):
            physical(batch, part == "audit", rows)
    for n, t in enumerate(("tasks_aligned", "science_examples", "force_local"), 4):
        for role in data.counts[t]:
            part = "train" if role == "play" else role
            if part not in SPLITS or (role == "play" and t != "force_local"):
                raise ValueError("Unexpected language split")
            for batch in data.batches(t, role, columns=["group", "split"], batch_size=chunk):
                questions(batch, part, rows[part], n)
    return rows


def concentration(names, values):
    """Count the groups accounting for half of the rows and the inverse concentration."""
    x = np.asarray(values, dtype=np.int64)
    if len(names) != len(x) or np.any(x < 0):
        raise ValueError("Invalid group counts")
    size = int(x.sum())
    if size == 0:
        return dict(total=0, groups=0)
    ordered = np.sort(x[x > 0])
    threshold = int(np.searchsorted(np.cumsum(ordered[::-1]), (size + 1) // 2)) + 1
    largest = int(ordered[-1])
    top = names[int(x.argmax())]
    squared = int(x @ x)
    return dict(
        total=size,
        groups=len(ordered),
        singletons=int((ordered == 1).sum()),
        largest=top,
        largest_rows=largest,
        groups_for_half=threshold,
        sum_of_squares=squared,
        effective_groups=round(size**2 / squared, 5),
    )


def summarize(rows, reference=None):
    if not rows:
        raise ValueError("No grouped observations")
    names = sorted(rows)
    by_size = np.array([rows[k] for k in names], dtype=np.int64)
    if (
        by_size.shape != (len(names), len(FIELDS))
        or (by_size[:, 1] <= 0).any()
        or (by_size[:, 1] > by_size[:, 0]).any()
        or (by_size[:, 0] > by_size[:, 2]).any()
        or (by_size[:, 3] > by_size[:, 0]).any()
    ):
        raise ValueError("Inconsistent frame accounting")
    report = {}
    if reference is not None:
        seen = np.fromiter((n in reference for n in names), dtype=np.bool_, count=len(names))
    for j, k in enumerate(FIELDS):
        col = by_size[:, j]
        stats = concentration(names, col)
        if reference is not None:
            # Only compare element sets across the ordinary folds. Each formula has one fold.
            same = np.fromiter(
                (n in reference and reference[n][j] > 0 for n in names),
                dtype=np.bool_,
                count=len(names),
            )
            for label, mask in (("in_train_frames", seen), ("in_train_same_field", same)):
                stats[label] = dict(groups=int((mask & (col > 0)).sum()), rows=int(col[mask].sum()))
        report[k] = stats
    return report


def combine(rows):
    out = {}
    for formula, values in rows.items():
        key = system(formula)
        counts = out.get(key)
        if counts is None:
            out[key] = values.copy()
        else:
            for i, x in enumerate(values):
                counts[i] += x
    return out


def export(rows, directory):
    """Write one compact, queryable table. Hash the logical CSV across compressions."""
    h = hashlib.sha256()
    directory.mkdir(exist_ok=True, parents=True)
    with (
        (directory / FILENAME).open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=5, mtime=0) as out,
    ):
        head = ("split,formula," + ",".join(FIELDS) + "\n").encode("ascii")
        h.update(head)
        out.write(head)
        for part in PARTS:
            buffer = bytearray()
            for k, counts in sorted(rows[part].items()):
                buffer.extend(
                    (part + "," + display(k) + "," + ",".join(map(str, counts)) + "\n").encode(
                        "ascii"
                    )
                )
                if len(buffer) > 1 << 20:
                    h.update(buffer)
                    out.write(buffer)
                    buffer.clear()
            h.update(buffer)
            out.write(buffer)
    return h.hexdigest()


def analyze(rows):
    report = {}
    train = combine(rows["train"])
    for part in PARTS:
        formulas = rows[part]
        systems = train if part == "train" else combine(formulas)
        block = dict(
            formulas=summarize(formulas),
            systems=summarize(systems, train if part != "train" else None),
        )
        if part == "audit":
            block["ordinary_assignment"] = {
                p: {
                    g: dict(zip(FIELDS, v, strict=True))
                    for g, v in sorted(formulas.items())
                    if g in rows[p]
                }
                for p in SPLITS
            }
        block["elements"] = len({k for s in systems for k in s.split(",")})
        report[part] = block
    return report


def build(data, directory, chunk):
    rows = collect(data, chunk)
    print("Reduced groups", {k: len(v) for k, v in rows.items()}, flush=True)
    report = analyze(rows)
    pick = {}
    for formula in SELECT:
        key = reduced(formula)
        part = split_for(key)
        pick[formula] = dict(
            group=key,
            part=part,
            ordinary=dict(zip(FIELDS, rows[part].get(key, [0] * len(FIELDS)), strict=True)),
            audit=dict(zip(FIELDS, rows["audit"].get(key, [0] * len(FIELDS)), strict=True)),
        )
    profile = dict(
        version="formulas-v1",
        snapshot=data.sha256,
        table=FILENAME,
        csv_sha256=export(rows, directory),
        splits=report,
        selected=pick,
    )
    atomic_json(directory / "formulas.json", profile)
    print(profile["csv_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts/formulas"))
    p.add_argument("--chunk", type=int, default=131072)
    p.add_argument(
        "--sha256",
        default=json.loads((Path(__file__).parents[1] / "reports/science-scores.json").read_text())[
            "snapshot"
        ],
    )
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.root.resolve()) or a.chunk <= 0:
        p.error("Use a different output folder and positive chunk size")
    build(Snapshot(a.root, sha256=a.sha256), a.out, a.chunk)


if __name__ == "__main__":
    main()
