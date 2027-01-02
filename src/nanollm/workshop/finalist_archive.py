"""Build the Finalist Starts archive and compare it with a local or published copy."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import finalist_starts as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as original
from . import tolerance_archive as tolerance
from .body_archive import BOOL, FLOAT, INT, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/finalist-starts.md")
RECEIPT = Path("reports/finalist-starts-dataset.json")
PROOF = Path("reports/finalist-starts-audit.json")
base, indexed, g, prior = original.base, original.indexed, original.g, original.prior
d = m.d
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in m.RAW)
MODS = tuple(
    dict.fromkeys(
        (
            *original.MODS,
            original,
            tolerance,
            m,
            m.contacts,
            m.rims,
            m.grid,
            m.grid.whole,
            m.grid.whole.results,
            m.grid.earlier,
        )
    )
)
COVERAGE = pa.schema(
    dict(
        drawing=TEXT,
        role=TEXT,
        start=INT,
        opening=INT,
        drive=TEXT,
        condition=TEXT,
        masks=pa.list_(INT, 3),
        prior_mask=INT,
        before=BOOL,
        passed=BOOL,
        pattern=TEXT,
        supply_eV=pa.list_(FLOAT, 3),
        uniform_eV=pa.list_(FLOAT, 3),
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


def tape(docs, k):
    if k not in m.RAW:
        raise ValueError("Not a launch archive")
    key = m.PLANS[k]
    return d.read(Path("reports", key + ".json.gz"), docs[k]["archive"], 40_000_000, packed=True)


def groups(docs, part):
    if part == "reference":
        meta = {m.grid.REF: docs["original"]["drawings"][m.grid.REF]}
        batches = original.starts(docs)
    elif part in ("two", "eight"):
        meta = docs[part]["drawings"]
        batches = tape(docs, part)
    else:
        raise ValueError("Expected earlier two-step measurements")
    for batch in batches:
        yield from m.audit.launches(batch, meta[batch["key"][2]], docs["service"])


def refinements(docs, part):
    drawings = docs["plan"]["drawings"]
    if part == "prior":
        old = tape(docs, "steps")
        if d.stamp(old) != docs["steps"]["payload"]:
            raise ValueError("Changed Brake Steps records")
        reuse = m.grid.reuse(sorted(drawings), old)
        rows = [dict(key=list(k), result=reuse[k]) for k in sorted(reuse)]
    elif part == "additional":
        rows = tape(docs, "result")
        if d.stamp(rows) != docs["result"]["payload"]:
            raise ValueError("Changed new measurements")
    else:
        raise ValueError("Expected 1 fs measurements")
    for q in rows:
        row, _ = m.decode_latest(tuple(q["key"]), q["result"], drawings, docs["service"])
        yield row


def make():
    docs, _, settings = plans()
    lab, parts, cut = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
        ("starts", "settings", g.table(m.game.starts(), original.START)),
        ("wheels", "geometry", g.table(m.wheels(lab, docs["plan"]), tolerance.WHEEL)),
    ]
    trials = {}
    for p in m.PARTS:
        rows = refinements(docs, p) if p in ("prior", "additional") else groups(docs, p)
        trial = original.bounded(rows, original.LAUNCH)
        trials[p] = trial.to_pylist()
        out.append(("launches", p, trial))
    bands, reused = m.verdict(trials, docs)
    out.append(("coverage", "recorded", original.bounded(m.coverage(bands, reused), COVERAGE)))
    if {(k, s): len(table) for k, s, table in out} != {
        (k, s): v for k, p in m.sizes().items() for s, v in p.items()
    }:
        raise ValueError("Changed finalist inventory")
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
        CARD, "AtomPile Finalist Starts", "coverage", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
