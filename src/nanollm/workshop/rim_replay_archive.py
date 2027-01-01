"""Keep the blind Eight Moves schedules, network inputs, paths and measurements separate."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import rim_replays as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as tables
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/rim-replays.md")
RECEIPT = Path("reports/rim-replays-dataset.json")
PROOF = Path("reports/rim-replays-audit.json")
base, indexed, g = tables.base, tables.indexed, tables.g
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))

RAW = tuple(m.PLANS[k] for k in m.RAW)
MODS = tuple(dict.fromkeys((*tables.MODS, tables, m, m.e, m.f, m.votes, m.grade, m.direct)))
PROBLEM = pa.schema(
    dict(index=INT, factor=INT, offset=INT, initial=TEXT, sites=pa.list_(pa.list_(INT, 2), 8))
)
TURN = pa.schema(
    dict(
        player=TEXT,
        index=INT,
        initial=TEXT,
        step=INT,
        x=INT,
        y=INT,
        before=TEXT,
        visible=TEXT,
        answer=TEXT,
        after=TEXT,
        changed=INT,
        model_group=TEXT,
        balanced=BOOL,
        historical=BOOL,
        coarse_mask=TEXT,
        coarse_passes=INT,
        coarse_credit=LONG,
        change=LONG,
    )
)
PROMPT = pa.schema(
    dict(model_group=TEXT, index=INT, visible=TEXT, prompt=TEXT, markers=pa.list_(TEXT, 16))
)
LOGIT = pa.schema(
    dict(model_group=TEXT, index=INT, network=TEXT, logits=pa.list_(pa.float32(), m.votes.FEATURES))
)
SCORE = pa.schema(
    dict(
        player=TEXT,
        index=INT,
        drawing=TEXT,
        balanced=BOOL,
        historical=BOOL,
        nominated=BOOL,
        mask=TEXT,
        robust=INT,
        credit=LONG,
        score=FLOAT,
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


def flights(raw, drawings, spec):
    for record in raw:
        yield from m.audit.launches(record, drawings[record["key"][2]], spec)


def parts(docs, original, raw, measurements, data, lab, stock, recipe, settings):
    a = docs["answers"]
    control = m.d.REFERENCE
    reference = docs["original"]["drawings"][control]
    fresh = docs["contact"]["drawings"]
    m.audit.geometry(lab, reference, control)
    for w, drawing in fresh.items():
        m.audit.geometry(lab, drawing, w)
    result = docs["results"]
    items = [
        ("plans", "settings", settings),
        ("rotors", "geometry", stock),
        ("cuts", "geometry", recipe),
        ("starts", "settings", g.table(m.gear.starts(), tables.START)),
        ("problems", "blind", g.table(m.e.material(original), PROBLEM)),
        (
            "turns",
            "paths",
            tables.bounded(
                m.turns(original, a, measurements["coarse"], docs["coarse"]["layout"]), TURN
            ),
        ),
        (
            "prompts",
            "model",
            tables.bounded(m.prompts(original, a, docs["encoding"]["encoding"]), PROMPT),
        ),
        ("logits", "model", tables.bounded(m.logits(raw), LOGIT)),
        *(
            (
                "fields",
                mode,
                tables.bounded(m.field_rows(mode, measurements[mode]), tables.REFINEMENT),
            )
            for mode in m.STAGES
        ),
        (
            "scores",
            "terminal",
            tables.bounded(m.terminals(original, a, result, docs["fine"]["layout"]), SCORE),
        ),
        (
            "launches",
            "reference",
            tables.bounded(
                flights(data["reference"], {control: reference}, docs["service"]), tables.LAUNCH
            ),
        ),
    ]
    if fresh:
        items.append(
            (
                "launches",
                "final",
                tables.bounded(flights(data["final"], fresh, docs["service"]), tables.LAUNCH),
            )
        )
    sizes = m.sizes(docs)
    if len(items) != sum(map(len, sizes.values())) or any(
        len(t) != sizes[k][s] for k, s, t in items
    ):
        raise ValueError("Different table sizes")
    return items


def make():
    docs, pins, settings = plans()
    lab, stock, recipe = tables.prior.stock()
    stamp = pins["answers"]
    a, original = m.votes.locked(stamp, deep=True)
    m.equal(a, docs["answers"])
    raw = m.d.read(m.e.TAPE, a["raw"], m.votes.LIMIT, packed=True)
    measurements = {mode: m.f.read(mode, pins[mode], stamp, a, original)[1] for mode in m.STAGES}
    m.equal(m.grade.locked(pins["results"], deep=True), docs["results"])
    h = docs["contact"]
    data = {
        "reference": tables.starts(docs),
        "final": m.d.read(m.direct.TAPE, h["archive"], m.direct.LIMIT, packed=True),
    }
    return docs, parts(docs, original, raw, measurements, data, lab, stock, recipe, settings)


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    d, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = m.sizes(d)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(CARD, "AtomPile Rim Replays", "turns", {k: turn_live.CAD[k] for k in ("S8", "H16")})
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
    return dict(dataset=sha, counts=m.sizes(d), **details(), **m.replay(db))
