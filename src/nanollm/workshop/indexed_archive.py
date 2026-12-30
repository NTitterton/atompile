"""Publish the 6,656-pattern motion search and both independent direct panels."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import tooth_launches as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import elastic_archive as earlier
from . import limit_rows as g
from . import motion_trials as t
from .body_archive import BOOL, FLOAT, INT, TEXT, VECTOR, encoded

s = t.search
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/tooth-launches.md")
RECEIPT = Path("reports/tooth-launches-dataset.json")
PROOF = Path("reports/tooth-launches-audit.json")
RULES = (
    "five-loads",
    "indexed-motion",
    "motion-search",
)
DOCS = (
    "pattern-inputs",
    "tooth-patterns",
    "tooth-motion",
    "mixed-results",
    "indexed-fields",
    "indexed-motion-pilot",
    "indexed-refinement",
    "reversible-teeth-plan",
    "motion-proposals",
    "motion-trials",
)
RAW = (
    "tooth-motion",
    "indexed-motion-pilot",
    "indexed-refinement",
    "motion-search",
    "motion-trials",
)
MODS = (
    m,
    m.game,
    m.game.codes,
    m.trial,
    m.pilot,
    m.old,
    m.old.g,
    m.old.g.brake,
    m.whole_pattern,
    m.joined,
    m.joined.st,
    m.joined.st.atoms,
    t,
    s,
    t.m,
    t.m.p,
    t.m.p.m,
    t.m.common,
    t.m.c,
    t.m.f,
    s.previous,
    s.paired,
    s.sim,
    s.src,
    s.x,
    g,
    g.earlier,
    earlier,
    base,
)
ROTOR = pa.schema(
    dict(
        gear=TEXT,
        sha256=TEXT,
        atomic_numbers=pa.list_(INT),
        positions_angstrom=VECTOR,
        bond_index=pa.list_(pa.list_(INT, 2)),
    )
)
MASK = pa.schema(
    dict(
        batch=INT, index=INT, grid=TEXT, word=TEXT, passed=TEXT, reserve=TEXT, trace=TEXT, count=INT
    )
)
PILOT = pa.schema(
    dict(
        grid=TEXT,
        word=TEXT,
        code=INT,
        opening=INT,
        motor=TEXT,
        start=TEXT,
        passed=BOOL,
        readings=pa.list_(FLOAT, len(m.pilot.COLUMNS)),
    )
)
KEY = dict(
    word=TEXT, code=INT, opening=INT, motor=TEXT, start=TEXT, tooth=INT, register=INT, clock=INT
)
LAUNCH = pa.schema(
    dict(
        **KEY,
        panel=TEXT,
        status=TEXT,
        passed=BOOL,
        motion_ok=BOOL,
        energy_limit=BOOL,
        failed=pa.list_(TEXT),
        mean_torque_pN_nm=FLOAT,
        supply_eV=FLOAT,
        steps=pa.int32(),
        result_json=TEXT,
    )
)
PAIR = pa.schema(
    dict(**KEY, first=BOOL, fine=BOOL, passed=BOOL, reference=BOOL, change=INT, lower_pN_nm=FLOAT)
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


def plans(partial=False):
    items = []
    for name, file in m.PLANS.items():
        if partial and name == "fresh":
            continue
        path = sources()[file + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing plans")
        items.append(dict(name=name, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {r["name"]: json.loads(r["content"]) for r in items}
    pins = {r["name"]: r["sha256"] for r in items}
    m.check(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def masks(log):
    for k, batch in enumerate(log):
        grid = m.game.SETTINGS[max(0, k - m.game.ROUNDS)]
        for i, (word, record) in enumerate(batch):
            outcome = m.game.Outcome.unpack(record)
            yield dict(
                batch=k,
                index=i,
                grid=grid,
                word=word,
                passed=record[0],
                reserve=record[1],
                trace=record[2],
                count=outcome.passed.bit_count(),
            )


def part(name, p):
    row = dict(
        gear=name,
        atomic_numbers=p.atoms.numbers.tolist(),
        positions_angstrom=p.atoms.xyz.tolist(),
        bond_index=[list(v) for v in p.bonds],
    )
    sha = t.m.f.signature(p)
    if m.signature(row) != sha:
        raise ValueError("Wrong drawing coordinates")
    return dict(sha256=sha, **row)


def rotors(d):
    driver = None
    for group in m.SPLITS:
        for word, expected in sorted(m.drawings(d, group).items()):
            gear, desc = t.m.p.assembly(word)
            if encoded(desc) != encoded(expected):
                raise ValueError("Different proposal or drawing")
            if driver is None:
                driver = part("S8", gear.driver)
                yield driver
            if driver["sha256"] != t.m.f.signature(gear.driver):
                raise ValueError("Driver changed")
            yield part(word, gear.follower)


def make(*, partial=False):
    docs, pins, settings = plans(partial)
    result = [("plans", "settings", settings)]
    log = s.raw(s.TAPE, s.LIMIT)
    if digest(s.TAPE) != docs["choices"]["trace"]:
        raise ValueError("Search history changed")
    selection = s.selections(pins["choices"])
    if selection["roles"] != docs["choices"]["roles"]:
        raise ValueError("Selection changed")
    pool, _ = m.selection(docs, log)
    result.append(("masks", "search", g.table(masks(log), MASK)))
    estimates = s.raw(s.COARSE.with_name(s.COARSE.name + ".gz"))
    estimates["matched"] = s.raw(s.SHORT.with_name(s.SHORT.name + ".gz"))
    result.append(("estimates", "pilot", g.table(m.pilot_rows(docs, estimates), PILOT)))
    result.append(("rotors", "geometry", g.table(rotors(docs), ROTOR)))
    _, old = t.m.archive("check", None, None)
    direct = m.verified(docs, "earlier", old)
    for label in m.SPLITS[:1] if partial else m.SPLITS:
        if label == "earlier":
            data = old
            scores = direct
        else:
            t.archive("check", None, pins["choices"], None)
            data = t.m.common.read(t.RECORDS, t.m.common.LIMIT)
            scores = m.verified(docs, label, data)
            m.grade(docs, pool, direct, scores)
        result.append(("launches", label, g.table(m.start_rows(data, scores), LAUNCH)))
        result.append(("paired", label, g.table(m.decisions(docs, label, scores, direct), PAIR)))
    return docs, result


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables = make()
    for name, split, table in tables:
        package.store(pkg, name, split, split, table)
    if pkg.totals != m.COUNTS:
        raise ValueError("Changed table sizes")
    pkg.finish(
        CARD, "AtomPile Tooth Launches", "paired", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=m.COUNTS,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different published controls")
    db = m.evidence(folder, sha256=sha)
    docs, tables = make()
    for name, split, table in tables:
        earlier.same(db, name, split, table)
    if m.plans(db) != docs:
        raise ValueError("Different plan content")
    stock = m.inventory(db, docs)
    grade = m.replay(db)
    return dict(
        dataset=sha,
        counts=m.COUNTS,
        **details(),
        atom_records=sum(len(r["atomic_numbers"]) for r in stock.values()),
        launches=sum(m.COUNTS["launches"].values()),
        estimates=docs["choices"]["estimates"],
        primary=grade["primary"],
    )
