"""Publish the exact released extension prompts in nine answer-free splits."""

from __future__ import annotations

import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from atombench import files, launch, transfer
from atompile import event_prompts as api
from atompile import guide, integrity, practice, practice_tables, snapshot, tables
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live

NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/event-prompts.md")
RECEIPT = Path("reports/event-prompts-dataset.json")
PROOF = Path("reports/event-prompts-audit.json")
INDEX = Path("reports/extension-questions.json")
MODULES = (api, files, launch, transfer, practice, practice_tables, guide, snapshot, tables)
INTS = {"position", "unit", "case_index", "view"}
SCHEMA = pa.schema([(k, pa.int32() if k in INTS else pa.string()) for k in api.COLUMNS])
SOURCE = Path("examples/benchmark/events.py")


def sources():
    return {
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path(files.CREDIT),
        INDEX.name: INDEX,
    }


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(p) for k, p in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in MODULES},
        raw={},
    )


def table(split, host):
    spec = api.definition(split)
    e = host["EVENTS"][spec.event]
    items = host["questions"](e, host["module"](spec.event))
    data = pa.Table.from_pylist(
        [api.fields(split, q, i) for i, q in enumerate(items)], schema=SCHEMA
    )
    if api.recover(split, data.to_pylist()) != items:
        raise ValueError("Changed task packet")
    return data


def entry():
    host = runpy.run_path(str(SOURCE))
    if digest(INDEX) != api.PIN or host["PIN"] != api.PIN:
        raise ValueError("Different list of nine events")
    doc = host["manifest"]()
    if set(doc["events"]) != {v.event for v in api.EVENTS.values()}:
        raise ValueError("Different set of events")
    for spec in api.EVENTS.values():
        e = doc["events"][spec.event]
        if (
            e["attempts"],
            e["bytes"],
            e["sha256"],
            e["reply"]["type"],
            e["reply"]["field"],
            e["role"],
        ) != (spec.count, spec.size, spec.sha256, spec.description, spec.field, spec.role):
            raise ValueError("Different event format")
    return host


def prepare(dest):
    host = entry()
    pkg = Package(dest, link_large=False)
    for k, p in sources().items():
        pkg.add(p, "provenance/" + k)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        for split, n in api.COUNTS["questions"].items():
            target = Path(scratch) / (split + ".parquet")
            pq.write_table(table(split, host), target, compression="zstd", compression_level=6)
            pkg.table("questions", split, target, rows=n)
    if pkg.totals != api.COUNTS:
        raise ValueError("Wrong question inventory")
    pkg.finish(
        CARD, "AtomBench Event Prompts", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    result = integrity.verify(dest, sha256=digest(dest / "manifest.json"))
    return dict(**result, counts=api.COUNTS, card=digest(CARD), **details())


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
            raise ValueError("Changed credits or public input index")
    db = api.evidence(folder, sha256=sha)
    host = entry()
    for split in api.EVENTS:
        if (
            db.schema("questions", split) != SCHEMA
            or list(api.records(db, "questions", split)) != table(split, host).to_pylist()
        ):
            raise ValueError("Unrecognized question columns or bytes")
    return dict(dataset=sha, counts=db.counts, **details(), **api.replay(db))
