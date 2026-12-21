"""Extend the carbon-site search to every force-bearing structure with other elements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import contact_coverage as cov
import contact_sites as links
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import stream
from atompile.fetch import atomic_json, digest

META = Path("reports/elements.json")
HEADER = [
    "split",
    "source",
    "geometry_sha256",
    "lock_id",
    "frame_row",
    "ordinal",
    *links.FIELDS[4:],
]


def reduce_frames(scan, batch, radius):
    """Only C and H participate in the triangle query. Return original site and row indices."""
    ns, z, p, b, c = cov.arrays(batch)
    starts = ns.cumsum() - ns
    h = z == 1
    carbon = z == 6
    nh = np.add.reduceat(h, starts, dtype=np.int64)
    nc = np.add.reduceat(carbon, starts, dtype=np.int64)
    pure = (nh + nc == ns) & (nc > 0)
    test = (nh > 0) & (nc > 0)
    counts = Counter(
        frames=len(ns),
        sites=len(z),
        hydrogen=int(nh.sum()),
        without_carbon=int(nh[nc == 0].sum()),
        carbon_frames=int(pure.sum()),
        carbon_h=int(nh[pure].sum()),
        mixed_frames=int((test & ~pure).sum()),
        mixed_h=int(nh[test & ~pure].sum()),
    )
    if not test.any():
        return counts, np.empty((0, 14), np.int32), np.empty((0, 14), np.int32)
    take = np.flatnonzero(test)
    lens = (nh + nc)[test]
    kept = np.flatnonzero((h | carbon) & np.repeat(test, ns))
    rows = cov.search(scan, lens, z[kept], p[kept], b[test], c[test], radius)
    i = rows[:, 0]
    source = take[i]
    compressed = (lens.cumsum() - lens)[i]
    local = starts[source]
    for col in (1, 2, 6):
        ok = rows[:, col] >= 0
        rows[ok, col] = kept[compressed[ok] + rows[ok, col]] - local[ok]
    rows[:, 0] = source
    inside = pure[source]
    original = rows[inside]
    original[:, 0] = pure.cumsum()[original[:, 0]] - 1
    return counts, original, rows[~inside]


def matches(rows, refs, cfg, counts):
    valid = rows[rows[:, 11] >= 0]
    counts["with_pair"] += len(valid)
    if len(valid) == 0:
        return valid, np.empty((0, len(refs)), np.int32)
    counts["short_pair"] += int(
        np.count_nonzero(valid[:, 11] <= round(cfg["pair_cutoff_angstrom"] * 1e6))
    )
    error = np.stack(
        [
            np.abs(valid[:, 10:13] - np.asarray(r["edges"], np.int32)).max(axis=1)
            for r in refs.values()
        ],
        axis=1,
    )
    for x in cfg["thresholds_angstrom"]:
        tol = round(x * 1e6)
        for j, reference in enumerate(refs):
            counts[reference + "_" + cov.label(tol)] += int((error[:, j] <= tol).sum())
    keep = error.min(axis=1) <= round(cfg["primary_angstrom"] * 1e6)
    return valid[keep], error[keep]


def extract(root, pin, split, part, refs, cfg, scratch, scan, batch_size):
    pure = hashlib.sha256()
    mixed = hashlib.sha256()
    counts = defaultdict(Counter)
    ordinal = total = carbon = 0
    last = 0
    path = scratch / (split + ".parquet")
    index = scratch / (split + ".csv")
    buffer = []
    size = 0
    with (
        pq.ParquetWriter(path, stream.SCHEMA, compression="zstd") as out,
        index.open("w", newline="") as f,
    ):
        table = csv.writer(f, lineterminator="\n")
        table.writerow(HEADER + list(refs))
        for batch in stream.frame_batches(
            root, sha256=pin, split=split, required=("forces",), batch_size=batch_size
        ):
            name = batch["source"][0].as_py()
            if not batch["source"].equals(pa.repeat(name, len(batch))):
                raise ValueError("Unexpected batch across sources")
            c, original, rows = reduce_frames(scan, batch, cfg["radius_angstrom"])
            original[:, 0] += carbon
            carbon += c["carbon_frames"]
            pure.update(original.astype("<i4", copy=False).tobytes())
            shifted = rows.copy()
            shifted[:, 0] += total
            mixed.update(shifted.astype("<i4", copy=False).tobytes())
            total += len(batch)
            if total // 2000000 > last:
                last = total // 2000000
                print(split, total, "frames checked,", ordinal, "new frames so far", flush=True)
            hits, errors = matches(rows, refs, cfg, c)
            c["hits"] = len(hits)
            if len(hits):
                idx, loc = np.unique(hits[:, 0], return_inverse=True)
                subset = batch.take(pa.array(idx))
                c["hit_frames"] = len(idx)
                buffer.append(subset)
                size += len(subset)
                info = subset.select(["geometry_sha256", "lock_id", "frame_row"]).to_pylist()
                for row, err, j in zip(hits, errors, loc, strict=True):
                    item = info[j]
                    table.writerow(
                        [
                            split,
                            name,
                            item["geometry_sha256"],
                            item["lock_id"],
                            item["frame_row"],
                            ordinal + int(j),
                            *row[1:].tolist(),
                            *err.tolist(),
                        ]
                    )
                ordinal += len(idx)
                if size >= 1024:
                    out.write_table(
                        pa.Table.from_batches(buffer).combine_chunks(), row_group_size=1024
                    )
                    buffer.clear()
                    size = 0
            counts[name].update(c)
        if buffer:
            out.write_table(pa.Table.from_batches(buffer).combine_chunks(), row_group_size=1024)
    totals = sum(counts.values(), Counter())
    expected = json.loads(META.read_bytes())["splits"][split]
    if (
        totals["frames"] != expected["totals"]["force_frames"]
        or totals["sites"] != expected["totals"]["force_sites"]
        or totals["hydrogen"] != expected["force_sites"]["H"]
        or totals["hydrogen"] != totals["carbon_h"] + totals["mixed_h"] + totals["without_carbon"]
        or ordinal != totals["hit_frames"]
        or totals["carbon_h"] != part["counts"]["hydrogen"]
        or carbon != part["counts"]["frames"]
        or pure.hexdigest() != part["observations"]
    ):
        raise ValueError(f"Hydrogen coverage or carbon identity changed for {split}")
    return dict(
        totals=totals,
        sources=counts,
        carbon=pure.hexdigest(),
        additional=mixed.hexdigest(),
        locator=digest(index),
        evidence=digest(path),
    )


def run(root, dest, batch_size):
    d = json.loads(links.CENSUS.read_bytes())
    cfg, refs = d["settings"], d["references"]
    if (
        cov.targets(cfg) != refs
        or d["kernel"] != digest(cov.SOURCE)
        or digest(Path(cov.__file__)) != d["reader"]
    ):
        raise ValueError("Unexpected search version")
    pin = json.loads(META.read_bytes())["snapshot"]
    dest.mkdir(parents=True, exist_ok=True)
    plan = dict(
        parent=pin,
        carbon=digest(links.CENSUS),
        source=digest(Path(__file__)),
        references=refs,
        threshold=cfg["primary_angstrom"],
    )
    with cov.kernel() as scan:
        for split, part in d["splits"].items():
            output = dest / split
            if output.exists():
                saved = json.loads((output / "report.json").read_bytes())
                if (
                    saved["plan"] != plan
                    or saved["locator"] != digest(output / (split + ".csv"))
                    or saved["evidence"] != digest(output / (split + ".parquet"))
                ):
                    raise ValueError("Use a fresh output directory for a changed study")
                print("Already checked", split, flush=True)
                continue
            with TemporaryDirectory(dir=dest) as tmp:
                scratch = Path(tmp) / "work"
                scratch.mkdir()
                record = extract(root, pin, split, part, refs, cfg, scratch, scan, batch_size)
                atomic_json(scratch / "report.json", dict(plan=plan, **record))
                if output.exists():
                    raise FileExistsError(output)
                scratch.rename(output)
            print(
                split, record["totals"]["hydrogen"], record["totals"]["hits"], "matches", flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        parser.error("Keep output separate from source")
    run(args.root, args.out, args.batch_size)
