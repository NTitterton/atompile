"""Build the Tooth Subsets archive and compare it with a local or published copy."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import tooth_subsets as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as original
from .body_archive import BOOL, INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/tooth-subsets.md")
RECEIPT = Path("reports/tooth-subsets-dataset.json")
PROOF = Path("reports/tooth-subsets-audit.json")
base, indexed, g, prior = original.base, original.indexed, original.g, original.prior
d = m.d
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = (m.PLANS["result"],)
MODS = tuple(
    dict.fromkeys(
        (*original.MODS, original, m, m.fine, m.s, m.s.poses, m.s.moves, m.s.f, m.s.survey)
    )
)
# A single launch fits in 32 bits. An order-weighted sum over starts can exceed that range.
VALUE = pa.int64()
SCENE = pa.struct(
    {
        **{k: v for k, v in original.TRIAL_FIELDS.items() if k != "drawing"},
        "sums_micro_eV": pa.list_(pa.list_(VALUE, 3)),
        "openings": pa.list_(VALUE, 16),
        "credit": VALUE,
    }
)
TYPES = dict(
    drawings=pa.schema(
        dict(
            drawing=TEXT,
            follower=TEXT,
            atoms=INT,
            mass_mDa=LONG,
            control=BOOL,
            previous=pa.list_(TEXT),
            short=SCENE,
            fine=SCENE,
        )
    ),
    members=pa.schema(
        dict(
            role=TEXT,
            subset=INT,
            drawing=TEXT,
            kept=pa.list_(INT),
            passes=INT,
            credit=VALUE,
            mask=TEXT,
            gained=INT,
            lost=INT,
            delta_credit=VALUE,
            finalist=BOOL,
            matched=BOOL,
            count_test=BOOL,
            chosen=BOOL,
            best=BOOL,
        )
    ),
    edges=pa.schema(
        dict(
            role=TEXT,
            before=INT,
            after=INT,
            site=INT,
            cut=TEXT,
            drawing=TEXT,
            edited=TEXT,
            orders=INT,
            gain=INT,
            loss=INT,
            robust=INT,
            credit=VALUE,
        )
    ),
    orders=pa.schema(
        dict(
            role=TEXT,
            index=INT,
            sites=pa.list_(INT),
            subsets=pa.list_(INT),
            counts=BOOL,
            matched=BOOL,
            first_count_or_score=INT,
            first_loss_or_score=INT,
        )
    ),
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


def tables(plan, results, lab, raw):
    for name, batch in zip(
        m.FIELDS,
        (
            m.drawing_rows(plan, raw, lab),
            m.member_rows(plan, results),
            m.edge_rows(plan, results),
            m.order_rows(plan, results),
        ),
        strict=True,
    ):
        yield name, "recorded", original.bounded(batch, TYPES[name])


def make():
    docs, pins, settings = plans()
    study = m.s.replay(pins["result"])
    if study != docs["result"]:
        raise ValueError("Changed results")
    lab, parts, cut = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
        ("starts", "settings", g.table(m.game.starts(), original.START)),
    ]
    raw = d.read(m.s.RAW, study["archive"], m.s.LIMIT, packed=True)
    out.extend(tables(docs["plan"], study["results"], lab, raw))
    if {(k, s): len(table) for k, s, table in out} != {
        (k, s): v for k, p in m.sizes().items() for s, v in p.items()
    }:
        raise ValueError("Incomplete wheel inventory")
    return docs, out


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = m.sizes()
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Tooth Subsets", "members", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
    return dict(dataset=sha, counts=m.sizes(), **details(), **m.replay(db))
