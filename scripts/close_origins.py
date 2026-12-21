"""Check each flagged separation at the source's original precision after verifying the object."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import archives, index
from atompile.catalog import Catalog
from atompile.fetch import atomic_json, check_receipt, digest, on_disk
from atompile.records import SYMBOLS
from atompile.snapshot import Snapshot

PAIR_TABLE = "close-pairs.csv.gz"


def parse_oc(path, ids):
    wanted = defaultdict(set)
    for i in ids:
        b, n = divmod(i, 1_000_000)
        wanted[b].add(n)
    for name, block in archives.members(path, (".extxyz.xz",), prefix=False):
        group = int(name.split("/")[-1].split(".")[0])
        if group not in wanted:
            continue
        rows = wanted.pop(group)
        body = archives._unxz(block)
        for j, (start, end) in enumerate(archives.intervals(body)):
            if j in rows:
                row = archives.extxyz(body[start:end], "source", j, mp=False)
                yield (
                    group * 1_000_000 + j,
                    (
                        row["atomic_numbers"],
                        row["positions_angstrom"],
                        row["cell_angstrom"],
                        row["pbc"],
                        row["forces_ev_a"],
                    ),
                )
        if not wanted:
            return


def parse_table(path, ids):
    cols = ["atomic_numbers", "positions", "cell", "pbc", "atomic_forces"]
    remaining = sorted(ids, reverse=True)
    with pq.ParquetFile(path) as f:
        begin = 0
        for j in range(f.metadata.num_row_groups):
            end = begin + f.metadata.row_group(j).num_rows
            if remaining[-1] < end:
                here = begin
                for b in f.iter_batches(
                    row_groups=[j], columns=cols, batch_size=4096, use_threads=False
                ):
                    while remaining and remaining[-1] < here + len(b):
                        pos = remaining.pop()
                        yield pos, tuple(b[k][pos - here].as_py() for k in cols)
                    here += len(b)
                    if not remaining:
                        return
                    if remaining[-1] >= end:
                        break
            begin = end


def assess(row, pairs):
    z, pos, cell, pbc, force = row
    n = len(z)
    fields = dict(n_atoms=n, atomic_numbers=z, positions_angstrom=pos, cell_angstrom=cell, pbc=pbc)
    h, _, _, _ = index.batch_keys(pa.RecordBatch.from_pylist([fields]))
    coord = h[0].tobytes().hex()
    if n != len(force) or not np.isfinite(force).all():
        raise ValueError("Incomplete original force field")
    peak = max(math.hypot(*v) for v in force)
    items = []
    for q in pairs:
        i, j = int(q["i"]), int(q["j"])
        shift = [int(q["shift_" + k]) for k in "xyz"]
        if (
            int(q["n_atoms"]) != n
            or coord != q["geometry_sha256"]
            or SYMBOLS[z[i]] != q["a"]
            or SYMBOLS[z[j]] != q["b"]
            or any(m != 0 and not flag for m, flag in zip(shift, pbc, strict=True))
            or not math.isclose(peak, float(q["max_force_ev_a"]), rel_tol=2e-6, abs_tol=1e-6)
        ):
            raise ValueError(
                f"Different order, coordinates, force maximum or image for {q['source']} row {q['source_row']}"
            )
        d = math.hypot(
            *(
                pos[j][k]
                - pos[i][k]
                + math.fsum(v * t[k] for v, t in zip(shift, cell, strict=True))
                for k in range(3)
            )
        )
        if not math.isfinite(d) or abs(d - float(q["angstrom"])) > 5e-4:
            raise ValueError("Unexpected change of separation at source precision")
        items.append(
            dict(
                geometry=q["geometry_sha256"],
                source_row=int(q["source_row"]),
                i=i,
                j=j,
                shift=shift,
                published=float(q["angstrom"]),
                upstream=d,
                peak=peak,
            )
        )
    return items


def verify(shard, path, rows, expected):
    # The lock can have a different upstream checksum type. Check the SHA-256
    # stored in the immutable v1 inventory, independently of the raw receipt.
    if check_receipt(shard, path).sha256 != expected or digest(path) != expected:
        raise ValueError("Raw file failed its inventory digest")
    select = {"colabfit": parse_table, "oc20": parse_oc}[shard.source.reader]
    checked = {}
    for i, r in select(path, set(rows)):
        if i in checked or i not in rows:
            raise ValueError("Unexpected raw row")
        checked[i] = assess(r, rows[i])
    if set(checked) != set(rows):
        raise ValueError("Could not recover source rows")
    return [q for i in sorted(checked) for q in checked[i]]


def run(a):
    summary = json.loads((a.reports / "close-pairs.json").read_bytes())
    source = Snapshot(a.snapshot, sha256=summary["parent"])
    manifest = {
        v["lock_id"]: v for b in source.batches("inventory", "catalog") for v in b.to_pylist()
    }
    path = a.reports / PAIR_TABLE
    catalog = Catalog.load()
    pin = digest(path)
    if pin != summary["files"][PAIR_TABLE]:
        raise ValueError("Different list of short distances")
    inputs = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            shard = catalog.by_key[r["source"] + "/" + r["object"]]
            if r["lock_id"] != shard.token:
                raise ValueError("Different upstream revision")
            inputs[shard.key][int(r["source_row"])].append(r)
    if a.source:
        inputs = {k: v for k, v in inputs.items() if catalog.by_key[k].source.id in a.source}
        if not inputs:
            raise ValueError("No such flagged source")
    results = []
    checked_bytes = 0
    program = digest(Path(__file__))
    for n, (key, rows) in enumerate(sorted(inputs.items()), 1):
        shard = catalog.by_key[key]
        ref = manifest[shard.token]
        setup = dict(token=shard.token, sha256=ref["sha256"], sample=pin, script=program)
        stamp = a.cache / (shard.token + ".json")
        if not stamp.exists():
            part = verify(shard, on_disk(shard, a.raw), rows, ref["sha256"])
            atomic_json(stamp, dict(settings=setup, pairs=part))
        record = json.loads(stamp.read_bytes())
        if record["settings"] != setup or len(record["pairs"]) != sum(map(len, rows.values())):
            raise ValueError("Different source check")
        results.extend(dict(key=key, **v) for v in record["pairs"])
        checked_bytes += shard.size
        if n % 20 == 0 or n == len(inputs) or shard.source.reader == "oc20":
            print(n, len(inputs), key, checked_bytes, len(results), flush=True)
    if not a.source and len(results) != summary["site_pairs"]:
        raise ValueError("Different pair count")
    refs = defaultdict(list)
    for r in results:
        refs[r["key"].split("/")[0]].append(r)

    def compare(items):
        return dict(
            frames=len({(r["key"], r["source_row"]) for r in items}),
            pairs=len(items),
            above_half=sum(r["upstream"] > 0.5 for r in items),
            largest_change=max(abs(r["published"] - r["upstream"]) for r in items),
            minimum=min(r["upstream"] for r in items),
            maximum_force=max(r["peak"] for r in items),
        )

    final = dict(
        parent=source.sha256,
        pair_table=pin,
        objects=len(inputs),
        bytes=checked_bytes,
        total=compare(results),
        by_source={k: compare(v) for k, v in sorted(refs.items())},
        shortest=sorted(results, key=lambda r: r["upstream"])[:5],
        largest_changes=sorted(results, key=lambda r: -abs(r["published"] - r["upstream"]))[:5],
        crossed=[r for r in results if r["upstream"] > 0.5],
    )
    atomic_json(a.out, final)
    print(final["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--raw", type=Path, default=Path(".local/pile/raw"))
    p.add_argument("--cache", type=Path, default=Path("runs/close-origins"))
    p.add_argument("--source", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if any(
        y.resolve().is_relative_to(x.resolve())
        for y in (args.out, args.cache)
        for x in (args.raw, args.snapshot)
    ):
        p.error("Keep output and receipts outside the raw files and snapshot")
    if args.source and args.out.name == "close-origins.json":
        p.error("Use separate output for a subset")
    pa.set_cpu_count(1)
    run(args)
