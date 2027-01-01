"""Produce and audit the portable Carbon Lineages edition of AtomPile."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import carbon_lineages as m
from atompile import integrity
from atompile import lineage_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import cut_archive as reference
from . import indexed_archive as indexed
from . import limit_rows as g
from . import support_archive as earlier
from .body_archive import FLOAT, INT, LONG, TEXT

e = m.e
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/carbon-lineages.md")
RECEIPT = Path("reports/carbon-lineages-dataset.json")
PROOF = Path("reports/carbon-lineages-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = ("evolving-search", "sign-readouts", "evolving-paths")
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            e,
            m.v,
            m.v.m,
            m.q,
            m.t,
            m.trial,
            m.trial.labels,
            m.repairs,
            e.bridge,
            e.r,
            earlier,
            reference,
            *reference.MODS,
        )
    )
)
HERE = dict(root=TEXT, arm=TEXT, generation=INT)
VISIT = dict(**HERE, turn=INT)
SITES = pa.list_(LONG)
EDIT = pa.schema(
    dict(
        **VISIT,
        parent=TEXT,
        rank=LONG,
        remove=SITES,
        fill=SITES,
        carbon_sha256=TEXT,
        novel=SITES,
        caps=INT,
        center_change_A=FLOAT,
    )
)
SPRING = pa.schema(
    dict(
        **VISIT,
        carbon_sha256=TEXT,
        lower=pa.list_(FLOAT),
        expected=pa.int64(),
        k_A2=pa.list_(FLOAT),
        margin=pa.int64(),
    )
)
MENU = pa.schema(
    dict(
        **HERE,
        order=INT,
        parent=TEXT,
        available=LONG,
        novel=LONG,
        examined=LONG,
        tried=INT,
        ranking=TEXT,
        reasons=pa.list_(TEXT),
        counts=pa.list_(LONG),
    )
)
POOL = pa.schema(dict(root=TEXT, arm=TEXT, position=INT, gear=TEXT, carbon_sha256=TEXT))
INPUT = pa.schema(
    dict(
        gear=TEXT,
        carbon_sha256=TEXT,
        context=INT,
        mass_mDa=LONG,
        nominal_pN_nm=INT,
        estimate_udeg=pa.list_(LONG, 8),
    )
)
TICKET = pa.schema(dict(root=TEXT, player=TEXT, gear=TEXT, carbon_sha256=TEXT))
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


def make():
    d, h, settings = plans()
    gear, parts, recipe = reference.stock(d)
    history = e.read(e.RAW, d["search"]["archive"], e.LIMIT, True)
    prior = m.c.read_archive(d["predictions"]["archive"])
    tape = d["choices"]["readouts"]
    raw = Path("reports/evolving-paths.json.gz")
    if digest(raw) != d["forces"]["raw"]:
        raise ValueError("Different force source")
    records = base.compressed(raw, 8_000_000)
    paths = list(m.repairs.paths(d["library"]["features"]))
    lab = m.factory(gear, paths, m.edits(history))
    panel = repeat.search(d, h, lab, history)
    votes = repeat.predictions(d, h, prior, tape)
    scores = repeat.trials(d, h, lab, records)
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
        ("paths", "geometry", table(paths, earlier.PATH)),
        ("edits", "geometry", table(m.edits(history), EDIT)),
        ("springs", "search", table(m.springs(history), SPRING)),
        ("menus", "search", table(m.menus(history), MENU)),
        ("pool", "search", table(m.pool(panel), POOL)),
        ("inputs", "test", table(m.inputs(panel), INPUT)),
        ("readouts", "test", table(m.old.readouts(prior), reference.READOUT)),
        ("readouts", "finalists", table(m.readouts(tape), reference.READOUT)),
        ("tickets", "test", table(m.tickets(votes), TICKET)),
        ("trials", "test", table(repeat.base.trial_rows(records), reference.TRIAL)),
        ("loads", "test", table(m.old.loads(scores), reference.LOAD)),
    ]
    for role, values in m.forecasts(votes):
        out.append(("forecasts", role, table(values, reference.DECISION)))
        out.append(("questions", role, table(m.questions(role, panel), reference.QUESTION)))
    expected = repeat.dimensions(d)
    if len(out) != sum(map(len, expected.values())) or any(
        expected[name][part] != len(data) for name, part, data in out
    ):
        raise ValueError("Unexpected lineage table sizes")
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
        CARD, "AtomPile Carbon Lineages", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
