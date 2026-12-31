"""Build the Balanced Cuts drawings, historical training and signed test archive."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import balanced_cuts as m
from atompile import cut_replay as repeat
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import four_cuts as study
from . import indexed_archive as indexed
from . import limit_rows as g
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

p, c = m.p, m.c
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/balanced-cuts.md")
RECEIPT = Path("reports/balanced-cuts-dataset.json")
PROOF = Path("reports/balanced-cuts-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = ("four-cuts", "all-cuts", "sign-readouts")
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            m.recipe,
            m.recipe.parts,
            m.joined,
            m.metrics,
            c,
            c.game,
            c.rules,
            p,
            m.rank,
            m.rule,
            m.rank.methods,
            m.rank.score,
            m.force,
            study,
            indexed,
            g,
            base,
            *indexed.MODS,
        )
    )
)
CUTS = pa.schema(dict(sha256=TEXT, content=TEXT))
DRAWING = pa.schema(
    dict(
        gear=TEXT,
        group=TEXT,
        paths=pa.list_(INT),
        mass_mDa=LONG,
        status=TEXT,
        nominated=BOOL,
        carbon_sha256=TEXT,
        follower_sha256=TEXT,
        caps=INT,
        center_change_A=FLOAT,
        k_A2=pa.list_(FLOAT),
        margin=pa.int64(),
    )
)
RANK = pa.schema(dict(group=TEXT, player=TEXT, position=INT, gear=TEXT, score=pa.int64()))
FEATURES = dict(mass_mDa=LONG, nominal_pN_nm=INT, estimate_udeg=pa.list_(LONG, p.COLS))
TRAIN = pa.schema(dict(id=INT, source=TEXT, gear=TEXT, **FEATURES, targets=pa.list_(INT, p.COLS)))
INPUT = pa.schema(dict(id=INT, gear=TEXT, group=TEXT, carbon_sha256=TEXT, **FEATURES))
QUESTION = pa.schema(dict(id=TEXT, prompt=TEXT))
TRIAL = pa.schema(dict(gear=TEXT, saved=INT, record_json=TEXT))
LOAD = pa.schema(
    dict(
        gear=TEXT,
        sign=TEXT,
        mass_mDa=LONG,
        signed_pN_nm=INT,
        actual_pN_nm=FLOAT,
        estimate_mdeg=FLOAT,
        along_mdeg=FLOAT,
        status=TEXT,
        valid=BOOL,
        returns=BOOL,
        passed=BOOL,
    )
)
READOUT = pa.schema(dict(player=TEXT, id=INT, shift=INT, logits=pa.list_(pa.float32(), p.COLS * 2)))
DECISION = pa.schema(dict(player=TEXT, id=INT, gear=TEXT, values=pa.list_(FLOAT, p.COLS)))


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


def table(values, schema):
    rows = list(values)
    if not rows or any(set(r) != set(schema.names) for r in rows):
        raise ValueError("Different table columns")
    return pa.Table.from_pylist(rows, schema=schema)


def stock(d):
    driver, body = study.p.c.stock()
    parts = [indexed.part("S8", driver), indexed.part("reference", body.base)]
    recipe = sources()["cut-recipe.json"].read_bytes()
    lab = m.recipe.library(*parts, m.recipe.parse(recipe))
    if d["recipe"] != json.loads(recipe):
        raise ValueError("Changed cut recipe")
    return (
        lab,
        table(parts, indexed.ROTOR),
        table([dict(sha256=m.recipe.PIN, content=recipe.decode())], CUTS),
    )


def questions(d, board, lab):
    ranks = d["rankings"]
    yield "drawings", "geometry", table(m.drawings(d["panel"], ranks["jobs"], lab), DRAWING)
    yield "rankings", "geometry", table(m.rankings(ranks), RANK)
    yield "training", "train", table(m.training(board), TRAIN)
    yield "inputs", "test", table(m.inputs(board), INPUT)
    for role in m.ROLES:
        yield "questions", role, table(m.questions(role, board), QUESTION)


def predictions(board, raw):
    yield "readouts", "test", table(m.readouts(raw), READOUT)
    for role, values in m.decisions(board, raw):
        yield "decisions", role, table(values, DECISION)


def tests(d, h, part):
    name = "four-cuts" if part == "nominated" else "all-cuts"
    ref = d["four-cuts" if part == "nominated" else "forces"]
    path = Path("reports") / (name + ".json.gz")
    raw = base.compressed(path, 8_000_000)
    if digest(path) != ref["raw"]:
        raise ValueError("Changed force data")
    scores = repeat.trials(d, h, part, raw)
    return scores, [
        ("trials", part, table(repeat.trial_rows(raw), TRIAL)),
        ("loads", part, table(m.loads(scores), LOAD)),
    ]


def make():
    d, h, settings = plans()
    lab, parts, recipe = stock(d)
    board, raw = c.verify(h["examples"], h["predictions"])
    if repeat.board(d) != board:
        raise ValueError("Replaced forecasting study")
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
    ]
    out.extend(questions(d, board, lab))
    out.extend(predictions(board, raw))
    records = {}
    for part in m.PARTS:
        records[part], tables = tests(d, h, part)
        out.extend(tables)
    repeat.sweep(d, records)
    repeat.assess(d, board, raw)
    if len(out) != sum(map(len, m.SIZES.values())) or any(
        m.SIZES[name][part] != len(data) for name, part, data in out
    ):
        raise ValueError("Changed Balanced Cuts table sizes")
    return d, out


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    d, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = m.SIZES
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Balanced Cuts", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
    d, tables = make()
    for name, part, table in tables:
        indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=m.SIZES, **details(), **m.replay(db))
