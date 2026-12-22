"""Publish the stationary contact scans and the geometry needed to interpret them."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joint_forecast as forecasts
import joint_records as rec
import joint_scans as scans
import joint_stock as stock
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.gears import edited_fields as fields
from nanollm.gears import joint, parts, surface, turn_live
from nanollm.gears import joint_motion as jm

CARD = Path("cards/edited-fields.md")
OUT = Path("artifacts/experiments/edited-fields")
REPORT = Path("reports/edited-fields.json")
FILES = (
    Path("sources/catalog.json"),
    Path("sources/objects.csv"),
    Path("third_party/Diamond_Machine_Parts.LICENSE"),
    joint.CONFIG,
    joint.MENU,
    turn_live.RECIPES,
    scans.REPORT,
    stock.OUT,
    forecasts.FORECAST,
)


def add(pkg, key, split, table):
    path = pkg.path.parent / f"{key}.parquet"
    pq.write_table(table, path, compression="zstd", compression_level=6, row_group_size=32768)
    pkg.table(key, split, path, rows=len(table))


def shard(pkg, m, k, grid):
    if grid.shape != (25, *fields.SLAB):
        raise ValueError("Incorrect raw contact scan")
    name = f"{m:02d}-{k}.parquet"
    path = pkg.path.parent / name
    with pq.ParquetWriter(
        path,
        fields.FIELD,
        compression="zstd",
        compression_level=5,
        use_dictionary=list(fields.ADDRESS),
        use_byte_stream_split=list(parts.OBSERVABLES),
    ) as writer:
        for i, slab in enumerate(grid):
            writer.write_table(fields.block(m, k, i, slab), row_group_size=fields.SIZE)
    with pq.ParquetFile(path) as reader:
        if reader.num_row_groups != 25:
            raise ValueError("Expected one row group per spacing")
        for i, slab in enumerate(grid):
            raw = fields.unpack(reader.read_row_group(i, use_threads=False), m, k, i)
            if not np.array_equal(raw.view("<u4"), slab.view("<u4")):
                raise ValueError("Changed atomic measurement bits in storage")
    if pkg.link_large:
        raise ValueError("Keep the release independent of scratch files")
    pkg.table("fields", fields.SPLIT[m], path, rows=len(grid) * fields.SIZE)
    path.unlink()


def build(root, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use a new package directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 12_000_000_000:
        raise OSError("Need space to stage the full fields")
    proof = scans.verified(root)
    meta = stock.verify_report()
    if meta["run"] != proof["plan"] or jm.catalog() != joint.catalog():
        raise ValueError("Inconsistent stock scans or programs")
    forecasts.check_receipt(jm.TABLE, forecasts.FORECAST)
    estimated = pq.read_table(jm.TABLE, use_threads=False)
    with TemporaryDirectory(dir=out.parent) as temp:
        pkg = Package(Path(temp) / "dataset", link_large=False)
        for f in FILES:
            pkg.add(f, "provenance/" + f.name)
        for name, table in fields.geometry().items():
            add(pkg, name, "train", table)
        for split in dict.fromkeys(fields.SPLIT):
            blocks = [
                estimated.slice(i * jm.ROWS, jm.ROWS)
                for i, s in enumerate(fields.SPLIT)
                if s == split
            ]
            add(pkg, "estimates", split, pa.concat_tables(blocks))
        for m in range(joint.N):
            for k in surface.CLOCKS:
                shard(pkg, m, k, scans.field(root, proof, m, k))
            print("Stored program", m, flush=True)
        pkg.finish(
            CARD, "AtomPile Edited Fields", "fields", {k: turn_live.CAD[k] for k in joint.KEYS}
        )
        sha = digest(pkg.path / "manifest.json")
        result = verify(pkg.path, sha256=sha)
        report = dict(
            **result,
            counts=dict(pkg.totals),
            reader=digest(Path(fields.__file__)),
            command=digest(Path(__file__)),
            card=digest(CARD),
            sources={p.name: digest(p) for p in FILES},
        )
        if out.exists() or out.is_symlink():
            raise FileExistsError("New package directory occupied")
        pkg.path.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=scans.ROOT)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Choose a new package receipt")
    book = build(args.root, args.dest)
    rec.ensure(args.out, book, True)
    print(book["bytes"], book["sha256"])
