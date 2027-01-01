"""Eight fixed assemblies under the same five brake settings and two step sizes."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import brake_tolerance as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as tables
from . import cut_loads as service
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/brake-tolerance.md")
RECEIPT = Path("reports/brake-tolerance-dataset.json")
PROOF = Path("reports/brake-tolerance-audit.json")
base, indexed, g = tables.base, tables.indexed, tables.g
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in m.RAW)
MODS = tuple(
    dict.fromkeys(
        (
            m,
            m.d,
            m.gear,
            m.audit,
            m.joined,
            m.loads,
            m.loads.g,
            m.cold,
            m.gear.tooth_recipe,
            tables,
            service,
            tables.prior,
            indexed,
            g,
            base,
            package,
        )
    )
)
WHEEL = pa.schema(
    dict(
        role=TEXT,
        drawing=TEXT,
        driver=TEXT,
        follower=TEXT,
        atoms=INT,
        pair_mDa=LONG,
        period=INT,
        moment_Da_A2=FLOAT,
    )
)
COVERAGE = pa.schema(
    dict(
        role=TEXT,
        drawing=TEXT,
        start=INT,
        opening=INT,
        drive=TEXT,
        condition=TEXT,
        at_5fs=INT,
        at_1p25fs=INT,
        together=INT,
        nominal=BOOL,
        all_five=BOOL,
        split_count=INT,
    )
)
LAUNCH = pa.schema(
    [
        *tables.LAUNCH,
        pa.field("role", TEXT),
        pa.field("over_budget", BOOL),
        pa.field("failures", pa.list_(TEXT)),
        pa.field("steps", LONG),
        pa.field("clearance", FLOAT),
        pa.field("peak_support_nN", FLOAT),
        pa.field("late_speed", FLOAT),
        pa.field("elapsed_ps", FLOAT),
    ]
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


def tape(docs, key, limit):
    name = m.PLANS[key]
    if name not in RAW:
        raise ValueError("Unknown measurement payload")
    return m.d.read(Path("reports") / (name + ".json.gz"), docs[key]["archive"], limit, packed=True)


def groups(docs):
    def read(k):
        return tape(docs, k, 64_000_000)

    a = docs["primary"]
    first = service.aligned(
        [
            (read("history"), {m.NAMES["uniform"]}),
            (read("previous"), {m.NAMES["irregular"]}),
            (read("nominal"), set(docs["nominal"]["names"])),
        ],
        a["names"],
    )
    second = service.aligned([(read("fresh"), set(m.cold.NAMES))], m.cold.NAMES)
    return first + read("primary") + second + read("second")


def make():
    docs, h, settings = plans()
    drawings = m.require(docs, h)
    raw = groups(docs)
    bands = m.streams(raw, docs, drawings)
    lab, parts, cut = tables.prior.stock()
    labels = (v for row in raw for v in m.labels(row, drawings, docs["service"]))
    items = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
        ("starts", "settings", g.table(m.gear.starts(), tables.START)),
        ("wheels", "geometry", g.table(m.wheels(lab, drawings), WHEEL)),
        ("coverage", "results", g.table(m.coverage(bands), COVERAGE)),
        ("launches", "measured", tables.bounded(labels, LAUNCH)),
    ]
    if len(items) != len(m.COUNT) or any(m.COUNT[k][s] != len(t) for k, s, t in items):
        raise ValueError("Changed number of wheels, starts or launch records")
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
        CARD, "AtomPile Brake Tolerance", "coverage", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
