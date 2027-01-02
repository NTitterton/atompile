"""Package the three-tooth intervention, launch records and binary forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import triple_starts as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as tables
from . import contact_archive as earlier
from . import tolerance_archive as old
from .body_archive import BOOL, FLOAT, INT, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/triple-starts.md")
RECEIPT = Path("reports/triple-starts-dataset.json")
PROOF = Path("reports/triple-starts-audit.json")
base, indexed, g = tables.base, tables.indexed, tables.g
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in ("earlier", "choices", "trials"))
MODS = tuple(dict.fromkeys((*earlier.MODS, earlier, m, m.queries, m.grades, m.rules, m.paired)))
EXAMPLE = pa.schema(dict(cuts=TEXT, brake_pN_nm=FLOAT, passed=BOOL))
PROMPT = pa.schema(
    dict(
        prompt_id=INT,
        background=INT,
        brake_pN_nm=FLOAT,
        center=INT,
        pass_digit=INT,
        order=TEXT,
        mode=TEXT,
        context=TEXT,
        options=pa.list_(TEXT),
        drawings=pa.list_(TEXT),
    )
)
SCORES = pa.schema(
    dict(prompt_id=INT, player=TEXT, zero=pa.list_(pa.float32()), one=pa.list_(pa.float32()))
)
GRADE = pa.schema(
    dict(
        case_id=INT,
        background=INT,
        drawing=TEXT,
        cuts=TEXT,
        brake_pN_nm=FLOAT,
        pass_5fs=BOOL,
        pass_1_25fs=BOOL,
        passed=BOOL,
        prediction=BOOL,
        **{
            mode + "_" + team + suffix: typ
            for mode in m.queries.MODES
            for team in m.queries.VOTES
            for suffix, typ in [("", BOOL), ("_margin", pa.int64())]
        },
    )
)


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
    m.require(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def split(items, kind, records, tag, schema):
    parts = {k: [] for k in m.COUNT[kind]}
    for row in records:
        parts[tag(row)].append(row)
    for label, rows in parts.items():
        items.append((kind, label, tables.bounded(rows, schema)))


def game(plan, tokens, known, scores):
    items = [("examples", "history", g.table(list(m.examples(known)), EXAMPLE))]
    prompts = m.presentations(plan, known, tokens["prompts"])
    split(items, "questions", prompts, lambda row: row["mode"], PROMPT)
    split(items, "logits", m.digits(scores), lambda r: prompts[r["prompt_id"]]["mode"], SCORES)
    return items


def make():
    docs, pins, settings = plans()
    q = m.queries
    m.expect(q.locked(pins["choices"]), docs["choices"])
    known = q.examples()
    raw = m.d.read(q.RAW, docs["choices"]["raw"], m.paired.LIMIT, packed=True)
    scores = m.forecasts(docs, raw)
    records = m.d.read(m.rules.RAW, docs["trials"]["archive"], 22_000_000, packed=True)
    m.compare(docs, records)
    lab, parts, cut = tables.prior.stock()
    wheels = list(m.wheels(lab, m.rules.names(docs["plan"])))
    measurements = m.measurements(records, wheels, docs["service"])
    items = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
        ("starts", "settings", g.table([m.start()], tables.START)),
        ("wheels", "geometry", g.table(wheels, old.WHEEL)),
        *game(docs["plan"], docs["tokens"], known, scores),
        ("launches", "measured", tables.bounded(measurements, earlier.LAUNCH)),
    ]
    grades = {k: [] for k in m.COUNT["grades"]}
    for part, row in m.cases(docs, records):
        grades[part].append(row)
    for label, values in grades.items():
        items.append(("grades", label, tables.bounded(values, GRADE)))
    if len(items) != sum(map(len, m.COUNT.values())) or any(
        m.COUNT[k][s] != len(t) for k, s, t in items
    ):
        raise ValueError("Unexpected table sizes")
    return docs, items


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = m.COUNT
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Triple Starts", "grades", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
    return dict(dataset=sha, counts=m.COUNT, **details(), **m.replay(db))
