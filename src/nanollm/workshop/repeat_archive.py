"""Package matched launches, conservative training labels and replay receipts."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import package

from . import evidence, repeat_report, shims
from . import mounting_repeats as study
from . import shim_archive as games
from . import two_archive as two

NAME = "mounting-repeats"
CARD = Path("cards/mounting-repeats.md")
RECEIPT = Path("reports/mounting-repeats-dataset.json")
PROOF = Path("reports/mounting-repeats-audit.json")
FOLDER = Path("artifacts/experiments") / NAME
LABEL = pa.struct(
    dict(
        agreement=pa.list_(pa.list_(pa.int8())),
        minimum=pa.list_(pa.float64()),
        maximum=pa.list_(pa.float64()),
        winners=pa.list_(pa.string()),
    )
)
TARGETS = pa.schema(
    [
        *[games.GAMES.field(k) for k in ("id", "installation", "machines", "candidate", "prompt")],
        pa.field("short", LABEL),
        pa.field("extended", LABEL),
    ]
)
WINDOWS = pa.schema(
    dict(
        id=pa.string(),
        candidate=pa.int16(),
        case=pa.string(),
        status=pa.string(),
        requested_steps=pa.int32(),
        steps=pa.int32(),
        angles=pa.list_(pa.float64()),
        early=pa.float64(),
        late=pa.float64(),
        **{"first_" + k: pa.int32() for k in study.LIMITS},
    )
)
COUNTS = {
    "rotors": 2,
    "games": 640,
    "labels": 128,
    "windows": 3024,
    "measurements": 30432,
    "receipts": 640,
}


def inputs():
    needed = games.inputs()
    return {
        **{
            k: needed[k]
            for k in (
                "two-drives.json",
                "two-drive-verifier.json",
                "selection.json",
                "resolution-plan.json",
                "resolution.json",
                "rivals.json",
                "robust.json",
                "joint-design.json",
                "catalog.json",
                "objects.csv",
                "Diamond_Machine_Parts.LICENSE",
            )
        },
        "shims.json": shims.CONFIG,
        "plan.json": study.CONFIG,
        "results.json": study.REPORT,
    }


def sources():
    return {k: digest(v) for k, v in inputs().items()}


def scripts():
    return {
        **games.scripts(),
        **{
            m.__name__: digest(Path(m.__file__))
            for m in (
                study,
                repeat_report,
                repeat_report.learn,
                repeat_report.learn.pairs,
                games,
                evidence,
            )
        },
    }


def locations(source, root):
    return {k: (source if k in study.EARLIER else root) / k for k in (*study.EARLIER, *study.NEW)}


def addresses():
    for stage in (*study.EARLIER, *study.NEW):
        for i in study.indices(stage):
            yield stage, study.filename(i), False


def all_tables(source, root):
    batches = []

    def emit(name, i, site, record):
        values = []
        designs = list(dict.fromkeys(shims.choices(site)))
        for j, (b, group) in enumerate(zip(designs, record["data"], strict=True)):
            for key, runs in group.items():
                for k, (case, row) in enumerate(zip(site.trials(), runs, strict=True)):
                    values.append(
                        two.measurement(
                            f"{name}.{i:04d}", j, key, k, b, case, study.mode(name), row
                        )
                    )
        batches.extend(pa.Table.from_pylist(values, schema=two.MEASUREMENTS).to_batches())

    report, rows, targets, windows = repeat_report.collect(source=source, root=root, emit=emit)
    compare_lock(json.loads(study.REPORT.read_bytes()), report)
    for name, table in (
        ("rotors", games.rotors()),
        ("games", pa.Table.from_pylist(rows, schema=games.GAMES)),
        ("labels", pa.Table.from_pylist(targets, schema=TARGETS)),
        ("windows", pa.Table.from_pylist(windows, schema=WINDOWS)),
        ("measurements", pa.Table.from_batches(batches)),
        ("receipts", evidence.collect(locations(source, root), addresses())),
    ):
        if len(table) != COUNTS[name]:
            raise ValueError("Unexpected size of " + name)
        yield name, "geometry" if name == "rotors" else "train", table


def details():
    return dict(
        protocol=study.PIN,
        package=digest(Path(__file__)),
        sources=sources(),
        counts={k: {"geometry" if k == "rotors" else "train": v} for k, v in COUNTS.items()},
    )


def prepare(dest, source, root):
    pkg = Package(dest, link_large=False)
    for key, path in inputs().items():
        pkg.add(path, "provenance/" + key)
    for key, split, table in all_tables(source, root):
        package.store(pkg, key, split, split, table)
        print(key, split, len(table), flush=True)
    pkg.finish(
        CARD, "AtomPile Mounting Repeats", "labels", {k: turn_live.CAD[k] for k in joint.KEYS}
    )
    if dict(pkg.totals) != details()["counts"]:
        raise ValueError("Unexpected counts")
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
        scripts=scripts(),
    )


def check(folder, sha, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use a new replay directory")
    integrity.verify(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != v for k, v in sources().items()):
        raise ValueError("Mismatched input files")
    db = Snapshot(folder, sha256=sha)
    if db.counts != details()["counts"]:
        raise ValueError("Unexpected table counts")

    def read(name, split):
        return pa.Table.from_batches(list(db.batches(name, split)))

    source, root = dest / "source", dest / "new"
    evidence.restore(read("receipts", "train"), locations(source, root), addresses())
    for name, split, expected in all_tables(source, root):
        stored = read(name, split)
        if name == "rotors":
            key = "positions_angstrom"
            if expected.schema != stored.schema or not expected.drop([key]).equals(
                stored.drop([key])
            ):
                raise ValueError("Wrong atom types or bonds")
            compare_lock(stored[key].to_pylist(), expected[key].to_pylist())
        elif not package.equivalent(name, expected, stored):
            raise ValueError("Mismatched " + name)
        print("Checked", name, split, len(expected), flush=True)
    return dict(dataset=sha, **details())
