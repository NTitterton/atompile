"""Publish the two right-angle transmission studies as one portable AtomPile dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_play as play
import bevel_transfer as transfer
import bounded_bevel as bounded
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.bevel import data, geometry, shafts, study

CARD = Path("cards/bevel.md")
REPORTS = Path("reports")
FILES = {
    "catalog.json": Path("sources/catalog.json"),
    "objects.csv": Path("sources/objects.csv"),
    "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    "bevel.json": study.CONFIG,
    "bevel-motor.json": bounded.PLAN,
    "bevel-transfer.json": transfer.PLAN,
    "bevel-checks.json": REPORTS / "bevel-checks.json",
    "bevel-motor-check.json": REPORTS / "bevel-motor-check.json",
}


def add(pkg, name, stage, table):
    """Store one study stage at a time using a fixed table schema across splits."""
    path = pkg.path.parent / "part.parquet"
    pq.write_table(table, path, compression="zstd", row_group_size=3072)
    if not pq.ParquetFile(path).read().equals(table):
        raise ValueError("Changed fields in storage")
    pkg.table(name, data.SPLIT.get(stage, stage), path, rows=len(table))


def reference(pkg, base):
    sites, edges = data.pieces()
    add(pkg, "sites", "train", sites)
    add(pkg, "bonds", "train", edges)
    add(pkg, "designs", "train", data.designs(base))
    shafts.load()
    pkg.table("supports", "train", shafts.TABLE, sha256=shafts.PIN, rows=8192)
    for slug, source in FILES.items():
        pkg.add(source, "provenance/" + slug)


def build(dest):
    cfg, base = bounded.settings()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new dataset directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        pkg = Package(scratch / "dataset", link_large=False)
        reference(pkg, base)
        source = {}
        for stage in study.STAGES:
            rows, _, proof = play.records(stage, base)
            source[stage] = proof
            add(pkg, "bearings", stage, data.encode(rows, stage))
            path = REPORTS / f"bevel-{stage}.json"
            pkg.add(path, "provenance/" + path.name, sha256=proof["source"])
        for name in ("shortlist", "selection"):
            path = REPORTS / f"bevel-{name}.json"
            pkg.add(path, "provenance/" + path.name)
        book = bounded.read()
        for stage in bounded.STAGES:
            rows = [r for r in book["rows"] if r["stage"] == stage]
            add(pkg, "motors", stage, data.encode(rows, stage, gear=cfg["gear"]))
        changes = transfer.read()
        if changes["plan"]["build"] != book["plan"]["build"]:
            raise ValueError("Mixed solver builds in torque comparison")
        for stage in transfer.settings()[0]["panels"]:
            rows = [r for r in changes["rows"] if r["stage"] == stage]
            add(pkg, "transfer", stage, data.encode(rows, stage, transfer=True))
        receipt = scratch / "sources.json"
        atomic_json(
            receipt,
            dict(
                bearings=source,
                transfer=dict(
                    archive=digest(transfer.OUT),
                    **{k: v for k, v in changes.items() if k != "rows"},
                ),
                motors=dict(
                    archive=digest(bounded.OUT), **{k: v for k, v in book.items() if k != "rows"}
                ),
            ),
        )
        pkg.add(receipt, "provenance/sources.json")
        pkg.finish(CARD, "AtomPile Bevel", "bearings", dict(SOURCE=geometry.RAW))
        sha = digest(pkg.path / "manifest.json")
        result = verify(pkg.path, sha256=sha)
        record = dict(
            **result,
            counts=dict(pkg.totals),
            sources=digest(receipt),
            cad=geometry.RAW,
            reader=digest(Path(data.__file__)),
            command=digest(Path(__file__)),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Choose a new directory")
        pkg.path.rename(dest)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("artifacts/experiments/bevel"))
    p.add_argument("--out", type=Path, default=REPORTS / "bevel-dataset.json")
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError("Choose a new receipt path")
    result = build(a.dest)
    atomic_json(a.out, result)
    print(result)
