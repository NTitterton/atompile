"""Produce and audit the portable Bridge Search edition of AtomPile."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import bridge_drawings as m
from atompile import bridge_replay as repeat
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import cut_archive as reference
from . import indexed_archive as indexed
from . import limit_rows as g
from . import support_archive
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

p, q, s = m.b, m.game, m.s
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/bridge-search.md")
RECEIPT = Path("reports/bridge-search-dataset.json")
PROOF = Path("reports/bridge-search-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = ("restored-paths-list", "bridge-logits", "bridge-rankings", "bridge-sample", "two-bridges")
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            p,
            p.rf,
            q,
            q.cpu,
            m.readout,
            s,
            m.screen,
            m.final,
            m.earlier,
            support_archive,
            repeat.base,
            reference,
            *reference.MODS,
        )
    )
)
table = reference.table
PATH = support_archive.PATH
PROGRAM = pa.schema({k: pa.uint8() for k in m.FIELDS})
IDENTITY = dict(gear=TEXT, level=INT, index=LONG)
STATUS = dict(status=TEXT, carbon_sha256=TEXT, caps=INT, drift_A=FLOAT)
BOUNDS = pa.list_(pa.int64(), 4)
SPRING = dict(k_A2=pa.list_(FLOAT), margin=pa.int64())
INSPECTION = pa.schema(dict(**IDENTITY, paths=pa.list_(INT, 8), **STATUS))
TRAIN = pa.schema(dict(id=LONG, paths=pa.list_(INT, 6), **STATUS, **SPRING))
BASIS = pa.schema(
    dict(
        ids=pa.list_(INT),
        sites=TEXT,
        geometry=TEXT,
        k_A2=pa.list_(FLOAT),
        net_atoms=INT,
        net_bonds=INT,
        delta=BOUNDS,
        marker=INT,
    )
)
QUESTION = pa.schema(dict(marker=INT, left=INT, right=INT, prompt=TEXT))
READOUT = pa.schema(
    dict(player=TEXT, context=INT, marker=INT, padding=BOOL, logits=pa.list_(pa.float32(), q.WIDTH))
)
COEFFICIENT = pa.schema(dict(marker=INT, ridge=pa.list_(FLOAT, 4)))
NOMINATION = pa.schema(dict(**IDENTITY, player=TEXT, position=INT, rank=LONG))
FORECAST = pa.schema(
    dict(
        **IDENTITY,
        paths=pa.list_(INT, 8),
        scores=pa.list_(pa.int64(), len(s.METHODS)),
        axes=pa.list_(INT, len(s.CHALLENGE)),
    )
)
MEASURE = pa.schema(dict(name=TEXT, carbon_sha256=TEXT, **SPRING, axes=BOUNDS))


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


def candidates(f, level, catalog):
    codes = p.matrix(f, level)
    if q.pack(codes, "u1") != catalog[str(level)]["sha256"]:
        raise ValueError("Different program inventory")
    return pa.table(m.columns(codes), schema=PROGRAM)


def collections(d, rows, raw, claims, springs):
    pairs = d["pairs"]
    f = pairs["features"]
    for level in m.LEVELS:
        yield "programs", m.split(level), candidates(f, level, pairs["catalog"])
    yield "paths", "geometry", table(m.earlier.paths(f), PATH)
    yield "inspections", "geometry", table(m.inspect_rows(f, claims), INSPECTION)
    yield "interactions", "basis", table(m.interactions(pairs), BASIS)
    yield "training", "train", table(m.training(rows), TRAIN)
    yield "questions", "pairs", table(m.question_rows(pairs), QUESTION)
    yield "readouts", "pairs", table(m.readouts(raw), READOUT)
    yield "coefficients", "train", table(m.coefficients(claims), COEFFICIENT)
    yield "nominations", "test", table(m.nominations(claims), NOMINATION)
    yield "forecasts", "test", table(m.forecasts(claims), FORECAST)
    yield "springs", "test", table(springs, MEASURE)


def make():
    d, h, settings = plans()
    stock, parts, recipe = reference.stock(d)
    f, rows = p.rf.locked(h["library"])
    if f != d["pairs"]["features"]:
        raise ValueError("Parent changed")
    repeat.history(d, rows)
    raw = m.readout.read_archive(d["logits"]["archive"])
    picks, claims = s.load(h["picks"])
    if picks != d["picks"]:
        raise ValueError("Wrong rankings")
    springs = p.read(m.screen.RAW, d["graded"]["archive"], m.screen.LIMIT, archive=True)
    repeat.selection(d, claims, springs)
    lab = m.Workshop(stock, f, {r["gear"]: r for r in m.inspect_rows(f, claims)})
    path = Path("reports/two-bridges.json.gz")
    if digest(path) != d["forces"]["raw"]:
        raise ValueError("Changed force trial")
    records = base.compressed(path, 12_000_000)
    results = repeat.trials(d, h, records, lab)
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
        *collections(d, rows, raw, claims, springs),
        ("trials", "test", table(repeat.base.trial_rows(records), reference.TRIAL)),
        ("loads", "test", table(repeat.base.m.loads(results), reference.LOAD)),
    ]
    expected = repeat.dimensions(d)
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
        CARD, "AtomPile Bridge Search", "programs", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
        if name == "programs":
            actual = pa.Table.from_batches(list(db.batches(name, part, batch_size=16384)))
            if not actual.equals(table):
                raise ValueError("Different program sequence")
        else:
            indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=expected, **details(), **m.replay(db))
