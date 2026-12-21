"""Compare force labels for identical stored inputs across independent source IDs."""

from __future__ import annotations

import itertools
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import index, records
from .fetch import atomic_json, digest

SIDE = pa.struct(
    {
        "source": pa.string(),
        "lock_id": pa.string(),
        "frame_row": pa.int64(),
        "source_row": pa.int64(),
        "method": pa.string(),
        "energy_ev": pa.float64(),
    }
)
SCHEMA = pa.schema(
    dict(
        geometry_sha256=pa.string(),
        group=pa.string(),
        split=pa.string(),
        n_atoms=pa.int32(),
        left=SIDE,
        right=SIDE,
        both_energies=pa.bool_(),
        equal_energy=pa.bool_(),
        both_forces=pa.bool_(),
        equal_forces=pa.bool_(),
        force_squared_error=pa.float64(),
        force_rmse_ev_a=pa.float64(),
        max_abs_error_ev_a=pa.float64(),
        eligible=pa.int32(),
        same_direction=pa.int32(),
        cosine_sum=pa.float64(),
    ),
    metadata={b"atompile": b"source-comparison-v1"},
)
NAME = "source_comparisons"


def compare(a, b):
    """Compare corresponding atoms, counting direction agreement only for resolved axes."""
    if a is None or b is None:
        return dict(both_forces=False)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not np.isfinite([a, b]).all():
        raise ValueError("Misaligned force arrays")

    def screen(x):
        size = np.linalg.norm(x, axis=1)
        ranks = np.sort(abs(x), axis=1)
        return (size > 0.05) & (size < 30) & (ranks[:, 1] <= 0.93 * ranks[:, 2])

    def axes(x):
        which = np.abs(x).argmax(1)
        return 2 * which + (x[np.arange(len(x)), which] < 0)

    valid = screen(a) & screen(b)
    x, y = a[valid], b[valid]

    def unit(f):
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    squared = float(np.sum((a - b) ** 2))
    return dict(
        both_forces=True,
        equal_forces=np.array_equal(a, b),
        force_squared_error=squared,
        force_rmse_ev_a=math.sqrt(squared / a.size),
        max_abs_error_ev_a=float(np.abs(a - b).max()),
        eligible=len(x),
        same_direction=int(np.sum(axes(x) == axes(y))),
        cosine_sum=float(np.sum(unit(x) * unit(y))),
    )


def compare_group(items):
    items = sorted(items, key=lambda v: v[0]["source"])
    row = items[0][0]
    n = row["sources"]
    split = "audit" if row["in_audit"] else row["composition_split"]
    if (
        n != len(items)
        or n < 2
        or len({v[0]["source"] for v in items}) != n
        or any(
            r[k] != row[k]
            for r, *_ in items
            for k in (
                "geometry_sha256",
                "n_atoms",
                "group",
                "sources",
                "in_audit",
                "composition_split",
            )
        )
    ):
        raise ValueError("Incomplete or inconsistent coordinate match")

    def side(r):
        return {f.name: r[f.name] for f in SIDE}

    for (a, fa), (b, fb) in itertools.combinations(items, 2):
        both = a["energy_ev"] is not None and b["energy_ev"] is not None
        yield dict(
            geometry_sha256=row["geometry_sha256"],
            n_atoms=row["n_atoms"],
            group=row["group"],
            split=split,
            left=side(a),
            right=side(b),
            both_energies=both,
            equal_energy=(a["energy_ev"] == b["energy_ev"] if both else None),
            **compare(fa, fb),
        )


def candidates(folder, manifest):
    """Read only the first occurrence for each source, in stored row order."""
    for name, item in sorted(manifest["files"].items()):
        role = item["role"]
        if role not in ("pool", "audit") or Path(name).name != name:
            raise ValueError("Bad index partition")
        file = folder / name
        reader = pq.ParquetFile(file)
        if (
            digest(file) != item["sha256"]
            or not reader.schema_arrow.equals(index.SCHEMA)
            or reader.metadata.num_rows != item["rows"]
        ):
            raise ValueError("Geometry index changed")
        for batch in reader.iter_batches(32768, use_threads=False):
            keep = pc.and_(pc.greater(batch["sources"], 1), batch["first_within_source"])
            selected = batch.filter(keep)
            yield from selected.to_pylist()


def rows_for(data, info, selected):
    """Re-hash every selected frame before measuring agreement."""
    f = data / info["frame_file"]
    reader = pq.ParquetFile(f)
    if digest(f) != info["frame_sha256"] or not reader.schema_arrow.equals(records.SCHEMA):
        raise ValueError("Frame table changed")
    targets = np.array([v["frame_row"] for v in selected], np.int64)
    if (np.diff(targets) <= 0).any() or targets[0] < 0 or targets[-1] >= reader.metadata.num_rows:
        raise ValueError("Invalid row order")
    off = 0
    for block in reader.iter_batches(batch_size=4096, use_threads=False):
        left, right = np.searchsorted(targets, [off, off + len(block)])
        positions = targets[left:right] - off
        off += len(block)
        if left == right:
            continue
        part = block.take(pa.array(positions))
        hashes, meta = index.source_batch(part, info, 0)
        keys = index.hex_column(hashes).to_pylist()
        for col in index.BASE.names:
            if col != "frame_row" and meta[col].to_pylist() != [
                r[col] for r in selected[left:right]
            ]:
                raise ValueError("Coordinate locator disagrees with input table")
        f = part["forces_ev_a"]
        dims = records.lens(f)
        values = f.flatten().flatten().to_numpy(zero_copy_only=False).reshape(-1, 3)
        bounds = np.r_[0, np.cumsum(dims)]
        for i, r in enumerate(selected[left:right]):
            if keys[i] != r["geometry_sha256"] or int(dims[i]) not in (0, r["n_atoms"]):
                raise ValueError("Force vectors do not match indexed positions")
            entry = dict(
                r, method=part["method"][i].as_py(), energy_ev=part["energy_ev"][i].as_py()
            )
            force = values[bounds[i] : bounds[i + 1]].copy() if dims[i] else None
            yield entry, force


def update(stats, row):
    name = row["left"]["source"] + "/" + row["right"]["source"]
    for k in (name, "total"):
        v = stats[k]
        v["pairs"] += 1
        v["same_method_string"] += int(
            row["left"]["method"] is not None and row["left"]["method"] == row["right"]["method"]
        )
        if row["both_energies"]:
            v["energy_pairs"] += 1
            v["equal_energy"] += int(row["equal_energy"])
        if row["both_forces"]:
            v["force_pairs"] += 1
            v["equal_forces"] += int(row["equal_forces"])
            v["force_sites"] += row["n_atoms"]
            for key in ("force_squared_error", "eligible", "same_direction", "cosine_sum"):
                v[key] += row[key]
            v["max_abs_error_ev_a"] = max(v["max_abs_error_ev_a"], row["max_abs_error_ev_a"])


def summarize(values):
    rows = {}
    for key, v in sorted(values.items()):
        stats = dict(v)
        if v["force_sites"]:
            stats["component_rmse_ev_a"] = math.sqrt(
                v["force_squared_error"] / (3 * v["force_sites"])
            )
        if v["eligible"]:
            stats["direction_agreement"] = v["same_direction"] / v["eligible"]
            stats["mean_cosine"] = v["cosine_sum"] / v["eligible"]
        rows[key] = stats
    return rows


def build(inventory, data, folder, dest):
    audit, files, roles = index.inventory(inventory)
    meta = index.load(folder / "manifest.json")
    if (
        audit["inventory_sha256"] != meta["inventory"]
        or meta["version"] != index.VERSION
        or meta["procedure"] != digest(Path(index.__file__))
        or dest.exists()
    ):
        raise ValueError("Different index, inventory, or existing output")
    lookup = {item["lock_id"]: item for item in files}
    groups = defaultdict(list)
    for k, (token, entries) in enumerate(
        itertools.groupby(candidates(folder, meta), key=lambda r: r["lock_id"]), 1
    ):
        parent = lookup[token]
        if roles[parent["source"]] != meta["sources"][parent["source"]]["role"]:
            raise ValueError("Source role changed")
        for row, force in rows_for(data, parent, list(entries)):
            groups[row["geometry_sha256"]].append((row, force))
        if k % 50 == 0:
            print(k, "input objects", len(groups), "matched geometries", flush=True)
    if len(groups) != meta["totals"]["across_sources"] or not groups:
        raise ValueError("Mismatched cross-source count")
    print(len(groups), "cross-source groups", flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp) / "compare"
        scratch.mkdir()
        buffers = defaultdict(list)
        stats = defaultdict(Counter)
        doc = dict(
            version="source-comparison-v1",
            inventory=meta["inventory"],
            index=digest(folder / "manifest.json"),
            producer=digest(Path(__file__)),
            matched_geometries=len(groups),
            files={},
        )

        def flush(split):
            rows = buffers[split]
            if not rows:
                return
            name = f"{split}-{len(doc['files']):04d}.parquet"
            out = scratch / name
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out, compression="zstd")
            doc["files"][name] = dict(split=split, rows=len(rows), sha256=digest(out))
            rows.clear()

        for sha in sorted(groups):
            for row in compare_group(groups[sha]):
                update(stats, row)
                split = row["split"]
                buffers[split].append(row)
                if len(buffers[split]) == 25000:
                    flush(split)
        for split in sorted(buffers):
            flush(split)
        doc["summary"] = summarize(stats)
        atomic_json(scratch / "manifest.json", doc)
        scratch.rename(dest)
    return doc


def add_release(package, folder, geometry):
    record = folder / "manifest.json"
    doc = index.load(record)
    if (
        doc["version"] != "source-comparison-v1"
        or digest(geometry / "manifest.json") != doc["index"]
        or digest(Path(__file__)) != doc["producer"]
        or doc["matched_geometries"]
        != index.load(geometry / "manifest.json")["totals"]["across_sources"]
    ):
        raise ValueError("Wrong comparison references")
    count = 0
    for name, item in doc["files"].items():
        if (
            Path(name).name != name
            or item["split"] not in ("audit", "train", "validation", "test")
            or not pq.ParquetFile(folder / name).schema_arrow.equals(SCHEMA)
        ):
            raise ValueError("Wrong comparison table")
        package.table(NAME, item["split"], folder / name, rows=item["rows"], sha256=item["sha256"])
        count += item["rows"]
    if doc["summary"]["total"]["pairs"] != count:
        raise ValueError("Incomplete source comparison")
    package.add(record, "provenance/source_comparisons.json")
