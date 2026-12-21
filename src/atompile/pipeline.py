"""Materialize a bounded physical view. Publish a shard only after QA."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

from .archives import PHONONS, archive_frames
from .fetch import atomic_json, check_receipt, digest, on_disk
from .grids import DENSITY, crystal_probes
from .parquet import read_frames
from .population import POPULATION
from .pubchemqc import FIELDS, read_pubchemqc
from .records import SCHEMA

PARQUET = {"colabfit", "density", "trajectory"}
BUILD_ID = "frames-v1"
SIDE_TABLES = {
    "pcq": ("orbitals", FIELDS),
    "omol25": ("population", POPULATION),
    "density": ("density", DENSITY),
    "qm9": ("density", DENSITY),
    "phonon": ("phonons", PHONONS),
}


def side_key(shard):
    return "omol25" if shard.source.id == "omol25" else shard.source.reader


def partition_path(dest, shard, prefix):
    key = shard.token[:16]
    if prefix and prefix < shard.size:
        key += f"-first-{prefix}"
    return dest / "frames" / shard.source.id / f"{key}.parquet"


def iter_frames(shard, path, stats, signals, *, every, batch_size, workers):
    if shard.source.reader == "pcq":
        yield from read_pubchemqc(shard, path, stats, signals, every=every, batch_size=batch_size)
    elif shard.source.reader in PARQUET:
        yield from read_frames(
            shard, path, stats, every=every, batch_size=batch_size, signals=signals
        )
        if shard.source.reader == "density":
            crystal_probes(shard, path, stats, signals)
    else:
        yield from archive_frames(
            shard, path, stats, signals, every=every, batch_size=batch_size, workers=workers
        )


def check_side_table(manifest, dest, validate=True):
    if "signal" not in manifest:
        return
    item = manifest["signal"]
    table = dest / item["output"]
    if table.stat().st_size != item["bytes"] or (validate and digest(table) != item["sha256"]):
        raise ValueError(f"Side table changed: {table}")


def write_side_table(dest, out, key, schema, signals):
    table = dest / key / out.parent.name / out.name
    table.parent.mkdir(parents=True, exist_ok=True)
    tmp = table.with_suffix(f".{os.getpid()}.partial")
    try:
        pq.write_table(pa.Table.from_pylist(signals, schema=schema), tmp, compression="zstd")
        check = pq.ParquetFile(tmp)
        if check.metadata.num_rows != len(signals) or not check.schema_arrow.equals(schema):
            raise ValueError(f"Invalid side table {table}")
        report = {
            "output": str(table.relative_to(dest)),
            "bytes": tmp.stat().st_size,
            "rows": len(signals),
            "sha256": digest(tmp),
        }
        tmp.replace(table)
        return report
    finally:
        tmp.unlink(missing_ok=True)


def materialize(
    shard, raw, dest, work, *, every=64, batch_size=4096, prefix=None, reserve=0, workers=1
):
    if every < 1 or batch_size < 1 or not 1 <= workers <= 16:
        raise ValueError("Use positive sampling interval and batch size and 1–16 workers")
    path = on_disk(shard, raw, prefix)
    receipt = check_receipt(shard, path, prefix)
    out = partition_path(dest, shard, prefix)
    log = work / shard.source.id / (out.stem + ".json")
    identity = {
        "build": BUILD_ID,
        "key": shard.key,
        "token": shard.token,
        "input_bytes": receipt.size,
        "input_sha256": receipt.sha256,
        "full_object": receipt.complete,
        "background_every": every,
        "output": str(out.relative_to(dest)),
    }
    if log.exists() and out.exists():
        done = json.loads(log.read_bytes())
        if not all(done.get(k) == v for k, v in identity.items()):
            raise ValueError(
                f"Existing data has a different recipe: {out}. Use a new output and work directory."
            )
        if done["output_sha256"] != digest(out):
            raise ValueError(f"Digest mismatch for {out}")
        if side_key(shard) not in SIDE_TABLES or "signal" in done:
            check_side_table(done, dest)
            return done
    start = time.monotonic()
    if digest(path) != receipt.sha256:
        raise ValueError(f"Changed input for {shard.key}")
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(f".{os.getpid()}.partial")
    stats = Counter()
    signals = []
    try:
        with pq.ParquetWriter(
            tmp,
            SCHEMA,
            compression="zstd",
            compression_level=3,
            use_dictionary=[
                "source",
                "object",
                "method",
                "software",
                "series",
                "stress_convention",
            ],
        ) as writer:
            chunks = []
            retained = 0
            for batch in iter_frames(
                shard, path, stats, signals, every=every, batch_size=batch_size, workers=workers
            ):
                if shutil.disk_usage(out.parent).free < reserve:
                    raise ValueError("Free space below configured reserve")
                chunks.append(batch)
                retained += len(batch)
                if retained >= batch_size or sum(c.nbytes for c in chunks) > 32 * 2**20:
                    writer.write_table(pa.Table.from_batches(chunks))
                    chunks = []
                    retained = 0
            if chunks:
                writer.write_table(pa.Table.from_batches(chunks))
        check = pq.ParquetFile(tmp)
        if check.metadata.num_rows != stats["frames"] or not check.schema_arrow.equals(SCHEMA):
            raise ValueError(f"Wrong number of frames or incompatible schema for {out}")
        if (
            stats["examined"]
            != stats["frames"]
            + stats["invalid_geometry"]
            + stats["sampled_out"]
            + stats["rejected"]
        ):
            raise ValueError(f"Frame accounting failed for {shard.key}")
        if not stats["examined"]:
            raise ValueError(f"No complete frames found in {shard.key}")
        report = {
            **identity,
            "stats": dict(sorted(stats.items())),
            "output_sha256": digest(tmp),
            "output_bytes": tmp.stat().st_size,
            "seconds": round(time.monotonic() - start, 3),
        }
        if side_key(shard) in SIDE_TABLES:
            key, schema = SIDE_TABLES[side_key(shard)]
            if not signals and receipt.complete:
                raise ValueError(f"No {key} observations for {shard.key}")
            report["signal"] = write_side_table(dest, out, key, schema, signals)
        tmp.replace(out)
        atomic_json(log, report)
        return report
    finally:
        tmp.unlink(missing_ok=True)


def coverage(shards, raw, dest, work, prefix=None, verify=False):
    """Rows without receipts never contribute to a count. Keep partial and full objects distinct."""
    summary = {}
    verified = []
    built = []
    for s in shards:
        length = min(prefix, s.size) if prefix is not None else s.size
        p = on_disk(s, raw, length)
        out = partition_path(dest, s, length)
        log = work / s.source.id / (out.stem + ".json")
        c = summary.setdefault(s.source.id, Counter())
        c.update(source_bytes=s.size, objects=1)
        if p.exists() and p.with_name(p.name + ".receipt.json").exists():
            receipt = check_receipt(s, p, length, rehash=verify)
            c.update(verified_bytes=receipt.size, full_objects=int(receipt.complete))
            verified.append([s.key, receipt.size, receipt.sha256])
        elif verify:
            raise ValueError(f"Missing input or receipt: {s.key}")
        if out.exists() and log.exists():
            manifest = json.loads(log.read_bytes())
            if (
                manifest["token"] != s.token
                or manifest["input_bytes"] != length
                or manifest["output_bytes"] != out.stat().st_size
                or (verify and manifest["output_sha256"] != digest(out))
            ):
                raise ValueError(f"Output changed: {s.key}")
            c.update(
                view_files=1, processed_input_bytes=length, view_bytes=manifest["output_bytes"]
            )
            c.update(manifest["stats"])
            built.append([s.key, manifest["output_sha256"]])
            if "signal" in manifest:
                check_side_table(manifest, dest, verify)
                item = manifest["signal"]
                key = SIDE_TABLES[side_key(s)][0]
                c.update({key + "_rows": item["rows"], key + "_bytes": item["bytes"]})
                built.append([s.key + "/" + key, item["sha256"]])

    def root(entries):
        return hashlib.sha256(
            json.dumps(sorted(entries), separators=(",", ":")).encode()
        ).hexdigest()

    totals = Counter()
    for v in summary.values():
        totals.update(v)
    return {
        "build": BUILD_ID,
        "verified_manifest_sha256": root(verified),
        "view_manifest_sha256": root(built),
        "totals": dict(totals),
        "sources": {k: dict(v) for k, v in summary.items()},
    }


def build(shards, args):
    dest, raw, work = args.data, args.raw, args.work
    if not args.names:
        raise ValueError("Choose input sources with 'atompile list'")
    done = 0
    for i, shard in enumerate(shards, 1):
        if shard.source.reader == "mmp":
            raise ValueError("Use nanollm build reference to preserve CAD-specific topology")
        prefix = min(shard.size, args.prefix_mb * 10**6) if args.prefix_mb is not None else None
        if prefix and prefix < shard.size and shard.source.reader in PARQUET:
            raise ValueError("A Parquet view needs the complete object")
        path = on_disk(shard, raw, prefix)
        if args.present and (
            not path.is_file() or not path.with_name(path.name + ".receipt.json").is_file()
        ):
            continue
        r = materialize(
            shard,
            raw,
            dest,
            work,
            every=args.every,
            batch_size=args.batch_size,
            prefix=prefix,
            reserve=args.reserve_gb,
            workers=args.workers,
        )
        done += 1
        print(
            f"[{i}/{len(shards)}] {shard.key}: {r['stats'].get('frames', 0):,} / {r['stats']['examined']:,} frames",
            flush=True,
        )
    if not done:
        raise ValueError("No matching local objects")
