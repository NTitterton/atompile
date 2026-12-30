"""Publish only prompt packets for three AtomBench tracks. All answers stay separate."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from atombench import edits, files, interiors, launch, practice, transfer
from atompile import benchmark_prompts as api
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live

NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/atombench.md")
RECEIPT = Path("reports/atombench-dataset.json")
PROOF = Path("reports/atombench-audit.json")
MODS = (api, api.earlier, api.earlier.packet, edits, files, interiors, launch, practice, transfer)
TEXT, INT = pa.string(), pa.int32()
SCHEMA = pa.schema(
    dict(
        id=TEXT,
        prompt=TEXT,
        track=TEXT,
        event=TEXT,
        view=TEXT,
        position=INT,
        response=TEXT,
        choices=INT,
        prompt_sha256=TEXT,
    )
)
# Only hashes of these input-only files are published. The simulation inputs
# for the transfer generators are unnecessary for a benchmark submission.
INPUTS = (
    "examples/benchmark/questions.jsonl",
    "examples/benchmark/rotated.jsonl",
    "reports/practice-questions.json",
    "reports/new-wheels.json",
    "reports/new-wheels.json.gz",
    "reports/launch-repair-plan.json",
    "reports/launch-training.json",
    "reports/launch-training.json.gz",
)


def sources():
    return dict(
        zip(
            ("catalog.json", "objects.csv", "Diamond_Machine_Parts.LICENSE"),
            (Path("sources/catalog.json"), Path("sources/objects.csv"), Path(files.CREDIT)),
            strict=True,
        )
    )


def details():
    return dict(
        package=digest(Path(__file__)),
        scripts={m.__name__: digest(Path(m.__file__)) for m in MODS},
        sources={k: digest(p) for k, p in sources().items()},
        inputs={k: files.digest(files.read(k)) for k in INPUTS},
        packets={k: api.expected(k) for k in api.COUNTS["questions"]},
    )


def table(split):
    api.expected(split)
    items = edits.track(split).questions() if split in api.NEW else practice.questions(split)
    rows = [api.fields(split, q, i) for i, q in enumerate(items)]
    data = pa.Table.from_pylist(rows, schema=SCHEMA)
    if api.recover(split, data.to_pylist()) != items:
        raise ValueError("Prompt representation changed")
    return data


def prepare(dest):
    pkg = Package(dest, link_large=False)
    for k, p in sources().items():
        pkg.add(p, "provenance/" + k)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        for split, n in api.COUNTS["questions"].items():
            target = Path(scratch) / (split + ".parquet")
            pq.write_table(table(split), target, compression="zstd", compression_level=6)
            pkg.table("questions", split, target, rows=n)
    if pkg.totals != api.COUNTS:
        raise ValueError("Wrong question inventory")
    pkg.finish(CARD, "AtomBench 1.0", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    result = integrity.verify(dest, sha256=digest(dest / "manifest.json"))
    return dict(**result, counts=api.COUNTS, card=digest(CARD), **details())


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
            raise ValueError("Different attribution")
    db = api.evidence(folder, sha256=sha)
    ids = set()
    sizes = {}
    for split, n in db.counts["questions"].items():
        received = api.questions(db, split)
        if list(api.earlier.records(db, "questions", split)) != table(split).to_pylist():
            raise ValueError("Question metadata or rows differ")
        if db.schema("questions", split) != SCHEMA or tuple(SCHEMA.names) != api.COLUMNS:
            raise ValueError("Changed prompt-only schema")
        sizes[split] = len(api.lines(split, received))
        pairs = {("practice" if split in practice.QUESTIONS else split, q["id"]) for q in received}
        if len(pairs) != n:
            raise ValueError("Duplicate prompt")
        ids.update(pairs)
    if len(ids) != 608:
        raise ValueError("Count reordered practice cases once")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        prompts=sum(api.COUNTS["questions"].values()),
        cases=len(ids),
        bytes_by_split=sizes,
    )
