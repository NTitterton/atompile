"""Build a portable inventory of verified inputs and normalized tables, including omissions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import Catalog
from .fetch import atomic_json, check_receipt, digest, on_disk, receipt_path, verify
from .pipeline import BUILD_ID, SIDE_TABLES, partition_path, side_key
from .records import SCHEMA

OBJECTS = pa.schema(
    {
        "source": pa.string(),
        "object": pa.string(),
        "role": pa.string(),
        "family": pa.string(),
        "version": pa.string(),
        "license": pa.string(),
        "bytes": pa.int64(),
        "checksum": pa.string(),
        "lock_id": pa.string(),
        "url": pa.string(),
        "status": pa.string(),
        "sha256": pa.string(),
        "examined": pa.int64(),
        "sampled_out": pa.int64(),
        "invalid_geometry": pa.int64(),
        "rejected": pa.int64(),
        "frames": pa.int64(),
        "atoms": pa.int64(),
        "frame_file": pa.string(),
        "frame_bytes": pa.int64(),
        "frame_sha256": pa.string(),
        "signal_file": pa.string(),
        "signal_bytes": pa.int64(),
        "signal_rows": pa.int64(),
        "signal_sha256": pa.string(),
    }
)


def inspect_table(path, schema, size, sha256, count):
    if path.stat().st_size != size or digest(path) != sha256:
        raise ValueError(f"Invalid file or digest for {path}")
    table = pq.ParquetFile(path)
    if table.metadata.num_rows != count or not table.schema_arrow.equals(schema):
        raise ValueError(f"Inconsistent schema or row count in {path}")


def inspect_object(shard, raw, dest, work, *, rehash=False, require_views=False):
    src = shard.source
    row = dict(
        source=src.id,
        object=shard.path,
        role=src.role,
        family=src.family,
        version=src.version,
        license=src.license,
        bytes=shard.size,
        checksum=shard.checksum,
        lock_id=shard.token,
        url=shard.url,
        status="missing",
    )
    f = on_disk(shard, raw)
    frame = partition_path(dest, shard, None)
    audit = work / src.id / (frame.stem + ".json")
    if not (f.is_file() and receipt_path(f).is_file()):
        if frame.exists() or audit.exists():
            raise ValueError(f"Orphaned normalized output for {shard.key}")
        return row, {}
    receipt = check_receipt(shard, f)
    if not receipt.complete or (rehash and receipt != verify(shard, f)):
        raise ValueError(f"Failed input check on {shard.key}")
    row.update(status="verified", sha256=receipt.sha256)
    if src.reader == "mmp":
        return row, {}
    if not (frame.is_file() and audit.is_file()):
        if require_views or frame.exists() or audit.exists():
            raise ValueError(f"Missing normalized output for {shard.key}")
        return row, {}
    report = json.loads(audit.read_bytes())
    expected = dict(
        key=shard.key,
        token=shard.token,
        input_bytes=shard.size,
        input_sha256=receipt.sha256,
        full_object=True,
        build=BUILD_ID,
        output=str(frame.relative_to(dest)),
    )
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Different build recipe or input {shard.key}")
    stats = Counter(report["stats"])
    if stats["examined"] != sum(
        stats[k] for k in ("frames", "rejected", "invalid_geometry", "sampled_out")
    ):
        raise ValueError(f"Source accounting error {shard.key}")
    inspect_table(frame, SCHEMA, report["output_bytes"], report["output_sha256"], stats["frames"])
    row.update(
        status="processed",
        frame_file=report["output"],
        frame_bytes=report["output_bytes"],
        frame_sha256=report["output_sha256"],
        **{
            k: stats[k]
            for k in ("examined", "sampled_out", "invalid_geometry", "rejected", "frames", "atoms")
        },
    )
    if side_key(shard) in SIDE_TABLES:
        kind, schema = SIDE_TABLES[side_key(shard)]
        signal = report["signal"]
        table = dest / kind / src.id / frame.name
        if str(table.relative_to(dest)) != signal["output"]:
            raise ValueError(f"Unexpected signal file for {shard.key}")
        inspect_table(table, schema, signal["bytes"], signal["sha256"], signal["rows"])
        row.update(
            signal_file=signal["output"],
            signal_bytes=signal["bytes"],
            signal_rows=signal["rows"],
            signal_sha256=signal["sha256"],
        )
        stats[kind + "_rows"] += signal["rows"]
    return row, stats


def audit_data(
    out,
    raw,
    dest,
    work,
    *,
    catalog=Path("sources"),
    names=(),
    rehash=False,
    require_views=False,
    require_all=False,
):
    entries = []
    by_source = {}
    total = Counter()
    for i, s in enumerate(Catalog.load(catalog).select(names), 1):
        row, stats = inspect_object(s, raw, dest, work, rehash=rehash, require_views=require_views)
        if row["status"] == "missing" and require_all:
            raise ValueError(f"Missing required source {s.key}")
        entries.append(row)
        counts = Counter(stats)
        counts.update(objects=1, source_bytes=s.size)
        if row.get("sha256"):
            counts.update(full_objects=1, verified_bytes=s.size)
        if row.get("frame_file"):
            counts.update(
                view_files=1,
                processed_input_bytes=s.size,
                view_bytes=row["frame_bytes"],
                side_bytes=row.get("signal_bytes", 0),
            )
        by_source.setdefault(s.source.id, Counter()).update(counts)
        total.update(counts)
        if i % 100 == 0 or (s.size > 5 * 10**9 and row["status"] != "missing"):
            print(
                f"{i} checked, {total['verified_bytes']:,} verified bytes, {total['frames']:,} frames",
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "objects.parquet"
    temporary = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(entries, schema=OBJECTS), temporary, compression="zstd")
    temporary.replace(path)
    body = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    report = dict(
        build=BUILD_ID,
        verification="raw and normalized rehashed"
        if rehash
        else "input receipts, normalized tables rehashed",
        inventory_sha256=digest(path),
        records_sha256=body,
        totals=dict(total),
        verified_sources=sum(bool(s["full_objects"]) for s in by_source.values()),
        complete_sources=sum(s["full_objects"] == s["objects"] for s in by_source.values()),
        sources=by_source,
    )
    atomic_json(out / "coverage.json", report)
    return report
