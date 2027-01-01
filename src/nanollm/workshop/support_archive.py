"""Produce and audit the portable Support Repairs edition of AtomPile."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import support_repairs as m
from atompile import support_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import cut_archive as reference
from . import indexed_archive as indexed
from . import limit_rows as g
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

p, r = m.p, m.r
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/support-repairs.md")
RECEIPT = Path("reports/support-repairs-dataset.json")
PROOF = Path("reports/support-repairs-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = ("restored-paths-list", "restored-paths", "support-logits", "support-forces")
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            p,
            r,
            m.rank,
            m.panel,
            m.panel.run,
            m.result,
            m.g,
            m.g.game,
            repeat.base,
            reference,
            *reference.MODS,
        )
    )
)
PATH = pa.schema(
    dict(
        edit=TEXT,
        path=INT,
        sites=pa.list_(LONG),
        angle_deg=INT,
        radius_tenth_A=INT,
        height_tenth_A=INT,
        energy_ppm=LONG,
        unrounded_ppm=FLOAT,
    )
)
PROGRAM = pa.schema(
    dict(
        id=LONG,
        gear=TEXT,
        removed=pa.list_(INT, 5),
        restored=INT,
        partition=TEXT,
        status=TEXT,
        carbon_sha256=TEXT,
        caps=INT,
        drift_A=FLOAT,
    )
)
SPRING = pa.schema(
    dict(
        id=LONG,
        gear=TEXT,
        carbon_sha256=TEXT,
        k_A2=pa.list_(FLOAT),
        margin=pa.int64(),
    )
)
FEATURE = pa.list_(LONG, 5)
INPUT = pa.schema(
    dict(
        id=TEXT,
        removed=pa.list_(INT, 5),
        menu=pa.list_(INT, 4),
        cuts=pa.list_(FEATURE, 5),
        fills=pa.list_(FEATURE, 4),
        twists_udeg=pa.list_(LONG, 8),
    )
)
TARGET = pa.schema(dict(id=TEXT, margins=pa.list_(pa.list_(LONG, 4), 4)))
NOMINATION = pa.schema(
    dict(player=TEXT, position=INT, gear=TEXT, first=BOOL, refined=BOOL, tested=BOOL)
)
READOUT = pa.schema(dict(player=TEXT, id=INT, shift=INT, logits=pa.list_(pa.float32(), m.WIDTH)))
DECISION = pa.schema(dict(player=TEXT, id=TEXT, choices=pa.list_(INT)))
table = reference.table


def sources():
    return {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in RULES},
        **{k + ".json": Path("reports") / (k + ".json") for k in DOCS},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={v.__name__: digest(Path(v.__file__)) for v in MODS},
        raw={k + ".json.gz": digest(Path("reports") / (k + ".json.gz")) for k in RAW},
    )


def plans():
    items = []
    for name, file in m.PLANS.items():
        path = sources()[file + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing plans")
        items.append(dict(name=name, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {r["name"]: json.loads(r["content"]) for r in items}
    pins = {r["name"]: r["sha256"] for r in items}
    repeat.require(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def collections(rows, d, board, raw):
    n = len(board["test"])
    f = d["library"]["features"]
    yield "paths", "geometry", table(m.paths(f), PATH)
    yield "programs", "geometry", table(m.programs(rows), PROGRAM)
    for split, labels in [("train", board["labels"]), ("test", d["result"]["targets"])]:
        yield "springs", split, table(m.springs(rows, split), SPRING)
        yield "inputs", split, table(m.menus(board[split]), INPUT)
        yield "targets", split, table(labels, TARGET)
    for role in m.TRACKS:
        yield "questions", role, table(m.questions(role, board["test"]), reference.QUESTION)
    yield "nominations", "search", table(m.nominations(d["submissions"]), NOMINATION)
    yield "readouts", "test", table(m.readouts(raw, n), READOUT)
    for role, records in m.decisions(d["picks"]["decisions"]):
        yield "decisions", role, table(records, DECISION)


def make():
    d, h, settings = plans()
    stock, parts, recipe = reference.stock(d)
    f, rows = r.locked(h["library"])
    if p.stamp(f) != p.SOURCE:
        raise ValueError("Different parent")
    lab = repeat.workshop(stock, f, rows)
    raw = m.g.read_archive(d["picks"]["archive"])
    board = repeat.board(d, rows)
    jobs = repeat.search(d, rows)
    repeat.assess(d, board, raw)
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
        *collections(rows, d, board, raw),
    ]
    for part, k in [("search", "comparison"), ("repair", "forces")]:
        path = Path("reports") / (m.PLANS[k] + ".json.gz")
        records = base.compressed(path, 8_000_000)
        if digest(path) != d[k]["raw"]:
            raise ValueError("Changed force trial")
        scores = repeat.trials(d, h, part, records, rows, lab)
        out.extend(
            [
                ("trials", part, table(repeat.base.trial_rows(records), reference.TRIAL)),
                ("loads", part, table(repeat.base.m.loads(scores), reference.LOAD)),
            ]
        )
    expected = repeat.dimensions(rows, board, jobs)
    if len(out) != sum(map(len, expected.values())) or any(
        expected[name][part] != len(data) for name, part, data in out
    ):
        raise ValueError("Wrong table sizes")
    return d, out, expected


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables, expected = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Support Repairs", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=expected,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different study sources")
    db = m.evidence(folder, sha256=sha)
    d, tables, expected = make()
    for name, part, table in tables:
        indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=expected, **details(), **m.replay(db))
