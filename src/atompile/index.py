"""An exact-coordinate index for the normalized geometry pool, independent of labels."""

from __future__ import annotations

import binascii
import hashlib
import json
import shutil
import struct
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .audit import OBJECTS
from .fetch import atomic_json, digest
from .records import SCHEMA as FRAME
from .records import exact_shape, lens
from .tasks import EXCLUDE, composition, split_for

VERSION = "cartesian-f32-v1"
PREFIX = hashlib.sha256(b"atompile/cartesian-f32-v1\0")
HEADER = struct.Struct("<IB")
COLUMNS = (
    "source",
    "object",
    "source_row",
    "n_atoms",
    "atomic_numbers",
    "positions_angstrom",
    "cell_angstrom",
    "pbc",
    "energy_ev",
    "forces_ev_a",
    "stress_native",
    "charges_e",
)
FIELDS = dict(
    source=pa.string(),
    object=pa.string(),
    lock_id=pa.string(),
    frame_row=pa.int64(),
    source_row=pa.int64(),
    n_atoms=pa.int32(),
    group=pa.string(),
    composition_split=pa.string(),
    pbc_mask=pa.uint8(),
    has_energy=pa.bool_(),
    has_forces=pa.bool_(),
    has_stress=pa.bool_(),
    has_charges=pa.bool_(),
)
COUNTS = np.dtype(
    [
        ("copies", "<u4"),
        ("sources", "<u2"),
        ("first", "?"),
        ("first_within_source", "?"),
        ("in_audit", "?"),
    ]
)
BASE = pa.schema(FIELDS)
SCHEMA = pa.schema(
    dict(
        **FIELDS,
        geometry_sha256=pa.string(),
        **{k: pa.from_numpy_dtype(COUNTS[k]) for k in COUNTS.names},
    ),
    metadata={b"atompile": VERSION.encode()},
)


def load(path):
    return json.loads(path.read_bytes())


def inventory(folder):
    meta = load(folder / "coverage.json")
    path = folder / "objects.parquet"
    table = pq.ParquetFile(path)
    if digest(path) != meta["inventory_sha256"] or not table.schema_arrow.equals(OBJECTS):
        raise ValueError("Inventory mismatch")
    rows = [row for row in table.read().to_pylist() if row["frame_file"] and row["frames"]]
    if not rows or sum(row["frames"] for row in rows) != meta["totals"]["frames"]:
        raise ValueError("Missing frame tables")
    seen, roles = set(), {}
    for row in rows:
        name = row["source"]
        if row["role"] not in ("pool", "audit") or row["status"] != "processed":
            raise ValueError("Unexpected source role or state")
        role = "audit" if name in EXCLUDE or row["role"] == "audit" else "pool"
        if roles.setdefault(name, role) != role or row["lock_id"] in seen:
            raise ValueError("Repeated frame source or different roles within source")
        expect = Path("frames") / name / (row["lock_id"][:16] + ".parquet")
        if (
            Path(row["frame_file"]) != expect
            or not name
            or not name.replace("-", "").replace("_", "").isalnum()
        ):
            raise ValueError("Unrecognized frame path")
        seen.add(row["lock_id"])
    rows.sort(key=lambda r: (roles[r["source"]], r["source"], r["object"]))
    return meta, rows, roles


@lru_cache(maxsize=32768)
def identity(numbers: bytes):
    group = composition(numbers)
    return group, split_for(group)


def coordinates(arr):
    data = pc.list_flatten(pc.list_flatten(arr)).to_numpy().astype("<f4", copy=True)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite coordinates")
    data[data == 0] = 0  # canonicalize the sign bit of floating point zero
    return memoryview(data).cast("B")


def batch_keys(batch):
    """Hash canonical binary vectors in native site order at the published precision."""
    n = len(batch)
    sizes = lens(batch["atomic_numbers"])
    flags = pc.list_flatten(batch["pbc"])
    numbers = pc.list_flatten(batch["atomic_numbers"])
    if (
        not np.all(sizes > 0)
        or not np.array_equal(sizes, batch["n_atoms"].to_numpy())
        or not exact_shape(batch["cell_angstrom"], 3)
        or not exact_shape(batch["positions_angstrom"], sizes)
        or not np.all(lens(batch["pbc"]) == 3)
        or flags.null_count
        or numbers.null_count
        or numbers.to_numpy().min() < 1
        or numbers.to_numpy().max() > 118
    ):
        raise ValueError("Invalid frame geometry")
    pbc = flags.to_numpy(zero_copy_only=False).reshape(n, 3).astype(np.uint8) @ np.array(
        [1, 2, 4], np.uint8
    )
    z = pc.cast(numbers, pa.uint8()).to_numpy().tobytes()
    cells = coordinates(batch["cell_angstrom"])
    xyz = coordinates(batch["positions_angstrom"])
    groups, split = [], []
    hashes = bytearray(32 * n)
    start = 0
    for i, (count, mask) in enumerate(zip(sizes.tolist(), pbc.tolist(), strict=True)):
        end = start + count
        atomic = z[start:end]
        group, role = identity(atomic) if count <= 512 else identity.__wrapped__(atomic)
        groups.append(group)
        split.append(role)
        h = PREFIX.copy()
        h.update(HEADER.pack(count, mask))
        h.update(atomic)
        h.update(cells[36 * i : 36 * (i + 1)])
        h.update(xyz[12 * start : 12 * end])
        hashes[32 * i : 32 * (i + 1)] = h.digest()
        start = end
    return np.frombuffer(hashes, dtype="V32"), groups, split, pbc


def source_batch(batch, row, start):
    hashes, groups, split, pbc = batch_keys(batch)
    if (
        any(
            batch[k].null_count or not pc.all(pc.equal(batch[k], row[k])).as_py()
            for k in ("source", "object")
        )
        or batch["source_row"].null_count
    ):
        raise ValueError("Wrong source for frame index")
    n = len(batch)
    table = pa.record_batch(
        [
            batch["source"],
            batch["object"],
            pa.repeat(row["lock_id"], n),
            pa.array(np.arange(start, start + n, dtype=np.int64)),
            batch["source_row"],
            batch["n_atoms"],
            pa.array(groups),
            pa.array(split),
            pa.array(pbc),
            pc.is_valid(batch["energy_ev"]),
            *[pa.array(lens(batch[k]) > 0) for k in ("forces_ev_a", "stress_native", "charges_e")],
        ],
        schema=BASE,
    )
    return hashes, table


def measure(folder, root, rows, roles, n):
    hashes = np.memmap(folder / "keys", mode="w+", dtype="V32", shape=n)
    sources = np.empty(n, np.uint16)
    names = sorted(roles)
    if len(names) >= 65536 or n >= 2**32:
        raise ValueError("Index cardinality exceeds supported counters")
    cursor = 0
    with pq.ParquetWriter(folder / "entries.parquet", BASE, compression="zstd") as writer:
        for i, row in enumerate(rows):
            path = root / row["frame_file"]
            file = pq.ParquetFile(path)
            if (
                not file.schema_arrow.equals(FRAME)
                or file.metadata.num_rows != row["frames"]
                or digest(path) != row["frame_sha256"]
            ):
                raise ValueError(f"Frame file changed at {path}")
            begin = cursor
            for batch in file.iter_batches(batch_size=16384, columns=COLUMNS, use_threads=False):
                values, entries = source_batch(batch, row, cursor - begin)
                writer.write_batch(entries)
                hashes[cursor : cursor + len(batch)] = values
                cursor += len(batch)
            if cursor - begin != row["frames"]:
                raise ValueError("Truncated frames")
            sources[begin:cursor] = names.index(row["source"])
            if (i + 1) % 100 == 0 or cursor == n:
                print(i + 1, "shards", cursor, "geometries", flush=True)
    if cursor != n:
        raise ValueError("Frame count mismatch")
    hashes.flush()
    return hashes, sources


def classify(hashes, sources, audits, result):
    """Sort within disjoint leading-byte buckets. Preserve source order inside each tie."""
    if not len(hashes) or len(hashes) != len(sources) or len(result) != len(hashes):
        raise ValueError("Expected aligned hash and source columns")
    high = hashes.view(np.uint8).reshape(-1, 32)[:, 0]
    bounds = np.r_[0, np.bincount(high, minlength=256).cumsum()]
    order = np.argsort(high, kind="stable")
    stats = Counter()
    histogram = Counter()
    largest = 0
    for i in range(256):
        indices = order[bounds[i] : bounds[i + 1]]
        if len(indices) == 0:
            continue
        indices = indices[np.argsort(hashes[indices], kind="stable")]
        keys = hashes[indices]
        origin = sources[indices]
        first = np.r_[True, keys[1:] != keys[:-1]]
        local = first | np.r_[False, origin[1:] != origin[:-1]]
        starts = np.flatnonzero(first)
        counts = np.diff(np.r_[starts, len(keys)])
        unique = np.add.reduceat(local, starts, dtype=np.int64)
        flags = np.bitwise_or.reduceat(np.where(audits[origin], 1, 2), starts)
        if np.any(unique > len(audits)):
            raise ValueError("Expected source-contiguous input")
        result["copies"][indices] = np.repeat(counts, counts)
        result["sources"][indices] = np.repeat(unique, counts)
        result["first"][indices] = first
        result["first_within_source"][indices] = local
        result["in_audit"][indices] = np.repeat((flags & 1) != 0, counts)
        stats.update(
            frames=len(keys),
            distinct=len(starts),
            repeated=int((counts > 1).sum()),
            across_sources=int((unique > 1).sum()),
            within_source_extras=int((~local).sum()),
            across_source_extras=int(local.sum() - len(starts)),
            pool_only=int((flags == 2).sum()),
            audit_only=int((flags == 1).sum()),
            shared_with_audit=int((flags == 3).sum()),
        )
        for k, v in zip(*np.unique(counts, return_counts=True), strict=True):
            histogram[str(int(k)) if k < 10 else "10+"] += int(v)
        largest = max(largest, int(counts.max()))
    if stats["distinct"] + stats["within_source_extras"] + stats["across_source_extras"] != len(
        hashes
    ):
        raise ValueError("Duplicate accounting mismatch")
    return dict(**stats, maximum_copies=largest, multiplicities=dict(histogram))


def hex_column(hashes):
    data = pa.py_buffer(binascii.hexlify(memoryview(hashes).cast("B")))
    offsets = pa.py_buffer(np.arange(len(hashes) + 1, dtype=np.int32) * 64)
    return pa.Array.from_buffers(pa.string(), len(hashes), [None, offsets, data])


def publish_index(scratch, target, hashes, classified, sizes, chunk=1_000_000):
    entries = pq.ParquetFile(scratch / "entries.parquet")
    batches = iter(entries.iter_batches(batch_size=32768, use_threads=False))
    batch = None
    offset = 0
    cursor = 0
    files = {}
    by_split = Counter()
    representatives = Counter()
    for role, n in sizes.items():
        left = n
        for part in range((n + chunk - 1) // chunk):
            name = f"{role}-{part:04d}.parquet"
            path = target / name
            length = min(left, chunk)
            written = 0
            with pq.ParquetWriter(
                path,
                SCHEMA,
                compression="zstd",
                use_dictionary=["source", "object", "lock_id", "group", "composition_split"],
            ) as writer:
                while written < length:
                    if batch is None or offset == len(batch):
                        batch = next(batches)
                        offset = 0
                    count = min(length - written, len(batch) - offset)
                    sub = batch.slice(offset, count)
                    sl = slice(cursor, cursor + count)
                    labels = classified[sl]
                    if role == "audit" and not labels["in_audit"].all():
                        raise ValueError("Leaked audit match")
                    result = pa.record_batch(
                        [
                            *sub.columns,
                            hex_column(hashes[sl]),
                            *(pa.array(labels[k]) for k in COUNTS.names),
                        ],
                        schema=SCHEMA,
                    )
                    if role == "pool":
                        split = result["composition_split"]
                        keep = pa.array(labels["first"] & ~labels["in_audit"])
                        for values, target_counts in (
                            (split, by_split),
                            (pc.filter(split, keep), representatives),
                        ):
                            for item in pc.value_counts(values).to_pylist():
                                target_counts[item["values"]] += item["counts"]
                    writer.write_batch(result)
                    offset += count
                    cursor += count
                    written += count
                    left -= count
            files[name] = dict(
                role=role, rows=length, bytes=path.stat().st_size, sha256=digest(path)
            )
        if left:
            raise ValueError("Unwritten geometry rows")
    if (
        cursor != len(hashes)
        or batch is None
        or offset != len(batch)
        or next(batches, None) is not None
    ):
        raise ValueError("Unexpected number of indexed geometries")
    return files, dict(pool=by_split, unique_without_audit=representatives)


def build(folder, root, dest, reserve_gb):
    if dest.exists():
        raise FileExistsError("Choose a fresh geometry index directory")
    meta, rows, roles = inventory(folder)
    n = meta["totals"]["frames"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Temporary keys, compressed index, count arrays and scratch tables.
    if (
        not np.isfinite(reserve_gb)
        or reserve_gb < 0
        or shutil.disk_usage(dest.parent).free < reserve_gb * 10**9 + 256 * n
    ):
        raise ValueError("Insufficient room for index and free-space reserve")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".geometry-") as td:
        scratch = Path(td)
        path = scratch / "data"
        path.mkdir()
        hashes, sources = measure(scratch, root, rows, roles, n)
        counts = np.memmap(scratch / "labels", mode="w+", dtype=COUNTS, shape=n)
        flags = np.asarray([roles[k] == "audit" for k in sorted(roles)])
        summary = classify(hashes, sources, flags, counts)
        counts.flush()
        print("Counted", summary["distinct"], "distinct geometries", flush=True)
        by_source = {}
        sizes = dict(audit=0, pool=0)
        begin = 0
        for name in sorted(roles, key=lambda x: (roles[x], x)):
            length = sum(r["frames"] for r in rows if r["source"] == name)
            piece = counts[begin : begin + length]
            first = piece["first_within_source"]
            if not (sources[begin : begin + length] == sorted(roles).index(name)).all():
                raise ValueError("Source order changed")
            by_source[name] = dict(
                role=roles[name],
                frames=length,
                distinct=int(first.sum()),
                repeated_rows=int((~first).sum()),
                present_in_other_sources=int((first & (piece["sources"] > 1)).sum()),
                matched_to_audit=int((first & piece["in_audit"]).sum()),
            )
            begin += length
            sizes[roles[name]] += length
        files, splits = publish_index(scratch, path, hashes, counts, sizes)
        if sum(splits["unique_without_audit"].values()) != summary["pool_only"]:
            raise ValueError("Incorrect representative count")
        report = dict(
            version=VERSION,
            inventory=meta["inventory_sha256"],
            records=meta["records_sha256"],
            procedure=digest(Path(__file__)),
            totals=summary,
            splits=splits,
            frame_files=len(rows),
            sources=by_source,
            files=files,
        )
        atomic_json(path / "manifest.json", report)
        path.rename(dest)
    return report


def add_release(package, folder, inventory_dir):
    proof = folder / "manifest.json"
    report = load(proof)
    meta, rows, roles = inventory(inventory_dir)
    if (
        report["version"] != VERSION
        or report["inventory"] != meta["inventory_sha256"]
        or report["records"] != meta["records_sha256"]
        or report["totals"]["frames"] != meta["totals"]["frames"]
        or report["frame_files"] != len(rows)
    ):
        raise ValueError("Geometry index addresses a different inventory")
    want = Counter()
    got = Counter()
    for row in rows:
        want[roles[row["source"]]] += row["frames"]
    sequence = Counter()
    for name, record in sorted(report["files"].items()):
        role = record["role"]
        if role not in ("pool", "audit") or name != f"{role}-{sequence[role]:04d}.parquet":
            raise ValueError("Out-of-order index")
        path = folder / name
        if path.stat().st_size != record["bytes"] or not pq.ParquetFile(path).schema_arrow.equals(
            SCHEMA
        ):
            raise ValueError("Unexpected index format")
        package.table("geometry_index", role, path, rows=record["rows"], sha256=record["sha256"])
        sequence[role] += 1
        got[role] += record["rows"]
    if got != want:
        raise ValueError("Missing indexed geometries")
    package.add(proof, "provenance/geometry_index.json")
