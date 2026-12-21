"""Bounded selection, source traceability, deduplication and split checks for SFT."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import Catalog
from .fetch import atomic_json, digest
from .population import contrast
from .pubchemqc import electronic_prompt
from .records import SCHEMA as FRAME
from .tasks import (
    EXCLUDE,
    SCHEMA,
    SPLITS,
    VERSION,
    Example,
    charge_prompt,
    energy_prompt,
    mode_prompt,
    seed,
    site_prompt,
)


def task_rows(shard, parquet, dest, limit):
    """Use complete full-object views only. Exact row numbers refer to the locked source."""
    reader = shard.source.reader
    if shard.source.role != "pool" or shard.source.id in EXCLUDE:
        raise ValueError("Evaluation-only input")
    file = pq.ParquetFile(parquet)
    if not file.schema_arrow.equals(FRAME):
        raise ValueError("Bad frame table")
    rng = np.random.default_rng(seed(f"{VERSION}/{shard.key}"))
    wanted = min(file.metadata.num_rows, limit)
    take = np.sort(rng.choice(file.metadata.num_rows, wanted, replace=False))
    signals = {}
    if reader in ("density", "qm9", "phonon", "pcq") or shard.source.id == "omol25":
        kind = "phonons" if reader == "phonon" else "density"
        if reader == "pcq":
            kind = "orbitals"
        if shard.source.id == "omol25":
            kind = "population"
        key = "system" if reader == "phonon" else "source_row"
        signal = pq.read_table(dest / kind / shard.source.id / parquet.name)
        signals = {r[key]: r for r in signal.to_pylist()}
        if len(signals) != len(signal):
            raise ValueError("Ambiguous side table")
    previous = {}
    offset = 0
    for batch in file.iter_batches(batch_size=4096, use_threads=False):
        start, stop = np.searchsorted(take, [offset, offset + len(batch)])
        selected = take[start:stop] - offset
        offset += len(batch)
        if not len(selected):
            continue
        for row in batch.take(pa.array(selected)).to_pylist():
            if (row["source"], row["object"]) != (shard.source.id, shard.path):
                raise ValueError("Mixed shard")
            ex = None
            if reader in ("density", "qm9") and (obs := signals.get(row["source_row"])):
                ex = charge_prompt(row, obs, rng)
            elif reader == "phonon" and (signal := signals.get(row["series"])):
                ex = mode_prompt(row, signal)
            elif reader == "pcq":
                ex = electronic_prompt(row, signals[row["source_row"]], rng)
            elif shard.source.id == "omol25":
                state = signals[row["source_row"]]
                if state["subset"] == "biomolecules":
                    continue
                ex = contrast(row, state, rng)
            if (
                not ex
                and row["n_atoms"] <= 18
                and row["energy_ev"] is not None
                and reader in {"trajectory", "colabfit"}
                and row["source"] not in {"carbon-gap", "carbon-layers"}
            ):
                group = (row["series"], tuple(row["atomic_numbers"]), row["method"])
                if previous.get(group) and rng.random() < 0.7:
                    ex = energy_prompt(previous[group], row, rng)
                if len(previous) > 100000:
                    previous.clear()
                previous[group] = row
            if not ex:
                first = str(
                    rng.choice(["force", "species", "angle", "shell"], p=[0.46, 0.30, 0.13, 0.11])
                )
                for task in dict.fromkeys([first, "force", "species", "angle", "shell"]):
                    ex = site_prompt(row, rng, task)
                    if ex:
                        break
            if ex:
                yield ex


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", compression_level=4) as writer:
            batch = []
            for row in rows:
                batch.append(row.row())
                if len(batch) == 4096:
                    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                    batch = []
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def stage(shard, dest, cache, work, *, limit=None):
    key = shard.token[:16]
    source = shard.source.id
    parquet = dest / "frames" / source / f"{key}.parquet"
    receipt = work / source / f"{key}.json"
    if not parquet.is_file() or not receipt.is_file():
        return None
    if shard.source.role != "pool" or source in EXCLUDE:
        return None
    audit = json.loads(receipt.read_bytes())
    if (
        not audit["full_object"]
        or audit["token"] != shard.token
        or audit["output_sha256"] != digest(parquet)
    ):
        raise ValueError(f"Unverified input {shard.key}")
    if "signal" in audit and digest(dest / audit["signal"]["output"]) != audit["signal"]["sha256"]:
        raise ValueError("Signal digest mismatch")
    per = {
        "interfaces": 30000,
        "carbon": 20000,
        "solids": 12000,
        "materials": 600,
        "electrons": 1000,
        "lattice": 2500,
        "molecules": 1100,
        "surfaces": 800,
        "omat24": 600,
        "pubchemqc": 1600,
    }
    cap = limit or per[shard.source.family]
    h = hashlib.sha256()
    for file in ("tasks.py", "curriculum.py", "population.py"):
        h.update(Path(__file__).with_name(file).read_bytes())
    if shard.source.reader == "pcq":
        h.update(Path(__file__).with_name("pubchemqc.py").read_bytes())
    h.update(str(cap).encode())
    h.update(audit["output_sha256"].encode())
    h.update(audit.get("signal", {}).get("sha256", "").encode())
    out = cache / source / (key + "-" + h.hexdigest()[:12] + ".parquet")
    if not out.exists():
        write(task_rows(shard, parquet, dest, cap), out)
    return out


def examples(files):
    for file in files:
        p = pq.ParquetFile(file)
        if not p.schema_arrow.equals(SCHEMA):
            raise ValueError(f"Different format {file}")
        for batch in p.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                yield Example.read(row)


def merge(files, dest, report, *, shard_size=25000):
    """Two passes. Drop all conflicting or cross-group prompts before writing any split."""
    if not files:
        raise ValueError("Missing supervision shards")
    count = Counter()
    seen = {}
    rejected = set()
    splits = {}
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            columns=["id", "group", "split", "answer", "actions"]
        ):
            for row in batch.to_pylist():
                group = row["group"]
                split = row["split"]
                if splits.setdefault(group, split) != split:
                    raise ValueError("Split group collision")
                key = row["id"]
                signature = (group, row["answer"], tuple(row["actions"]))
                if key in seen:
                    count["repeated_inputs"] += 1
                    if signature != seen[key]:
                        rejected.add(key)
                else:
                    seen[key] = signature
    count["ambiguous_inputs"] = len(rejected)
    delivered = set()
    by_split = {s: Counter() for s in SPLITS}
    by_source = {s: Counter() for s in SPLITS}
    buffer = defaultdict(list)
    manifest = {}

    def emit(split):
        if not buffer[split]:
            return
        piece = count[split + "_files"]
        key = f"{split}/{piece:04d}.parquet"
        path = dest / key
        write(buffer[split], path)
        manifest[key] = dict(
            rows=len(buffer[split]), bytes=path.stat().st_size, sha256=digest(path)
        )
        count[split + "_files"] += 1
        buffer[split] = []

    for ex in examples(files):
        if ex.id in rejected or ex.id in delivered:
            continue
        delivered.add(ex.id)
        buffer[ex.split].append(ex)
        count[ex.split] += 1
        by_split[ex.split][ex.task] += 1
        by_source[ex.split][ex.source] += 1
        if len(buffer[ex.split]) >= shard_size:
            emit(ex.split)
    if len(delivered) + len(rejected) != len(seen):
        raise ValueError("Merge accounting mismatch")
    for split in SPLITS:
        emit(split)
    stale = {str(p.relative_to(dest)) for p in dest.glob("*/*.parquet")} - set(manifest)
    if stale:
        raise ValueError(f"Found stale parts {sorted(stale)}. Choose a fresh output folder.")
    summary = dict(
        version=VERSION,
        counts=dict(count),
        tasks=by_split,
        sources=by_source,
        groups=dict(Counter(splits.values())),
        files=manifest,
    )
    atomic_json(report, summary)
    return summary


def build(args):
    items = Catalog.load().select(args.names)
    jobs = [s for s in items if s.source.role == "pool" and s.source.id not in EXCLUDE]
    from concurrent.futures import ThreadPoolExecutor

    def process(s):
        return stage(s, args.data, args.cache, args.work, limit=args.per_object)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        files = []
        for i, f in enumerate(pool.map(process, jobs)):
            if f is None:
                continue
            files.append(f)
            print(
                f"[{i + 1}/{len(jobs)}] {f.parent.name} {pq.ParquetFile(f).metadata.num_rows:,}",
                flush=True,
            )
    if args.include:
        files.extend(args.include)
    if not args.stage_only:
        report = merge(files, args.output, args.report)
        print(report["counts"], flush=True)
