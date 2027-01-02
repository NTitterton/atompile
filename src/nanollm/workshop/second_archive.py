"""Produce and audit the portable Second Gears edition of AtomPile."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import second_gears as m
from atompile import second_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import cut_archive as reference
from . import indexed_archive as indexed
from . import light_archive as dynamic
from . import limit_rows as g
from . import lineage_archive as previous
from . import support_archive as earlier
from .body_archive import FLOAT, INT, LONG, TEXT

e = m.e
NAME = m.NAME
GEOMETRY = Path("reports/second-gears-geometry.json")
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/second-gears.md")
RECEIPT = Path("reports/second-gears-dataset.json")
PROOF = Path("reports/second-gears-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = (
    "second-split-search",
    "second-split",
    "second-drive",
    "split-drive",
)

MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            m.s,
            m.old,
            m.contest,
            repeat.original,
            repeat.motion.prior,
            repeat.motion,
            repeat.motion.force,
            previous,
            dynamic,
            *previous.MODS,
            *dynamic.MODULES,
        )
    )
)
table = reference.table
GROUP = dict(root=TEXT, loss=INT)
ROUND = dict(**GROUP, generation=INT)
VISIT = dict(**ROUND, turn=INT)
SITES = pa.list_(LONG)
ROOTS = pa.schema(
    dict(
        root=TEXT, removed=SITES, carbon_sha256=TEXT, follower=TEXT, caps=INT, center_change_A=FLOAT
    )
)
CHANGE = pa.schema(
    dict(
        **VISIT,
        parent=TEXT,
        remove=pa.list_(SITES),
        fill=SITES,
        carbon_sha256=TEXT,
        caps=INT,
        center_change_A=FLOAT,
    )
)
WHEEL = pa.schema(
    dict(
        **VISIT,
        carbon_sha256=TEXT,
        follower_sha256=TEXT,
        mass_mDa=LONG,
        atoms=LONG,
        bonds=LONG,
        caps=INT,
        center_change_A=FLOAT,
        visits=INT,
    )
)
SPRING = pa.schema(
    dict(
        **VISIT,
        carbon_sha256=TEXT,
        k_A2=pa.list_(FLOAT),
        margin=pa.int64(),
        ancestor=TEXT,
        rank=LONG,
        stream=INT,
        estimate=pa.int64(),
        lower=pa.list_(FLOAT),
    )
)
STAGE = pa.schema(dict(**ROUND, count=INT, menus_json=TEXT))
TICKET = pa.schema(dict(**VISIT, method=TEXT, drawing=TEXT, carbon_sha256=TEXT))


CASE = pa.schema(
    dict(
        drawing=TEXT,
        carbon_sha256=TEXT,
        loss=INT,
        generation=INT,
        turn=INT,
        ancestor=TEXT,
        margin=pa.int64(),
        input_index=INT,
        mass_mDa=LONG,
        nominal_pN_nm=INT,
        estimate_udeg=pa.list_(LONG),
    )
)
FORECAST = pa.schema(
    dict(drawing=TEXT, group=TEXT, method=TEXT, rank=INT, sign=TEXT, probability=pa.float64())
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
    repeat.require(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def verify_geometry(pin, reverse=False):
    """Compare the portable formula against the original builder for every distinct drawing."""
    cfg = m.s.settings()
    report = m.s.locked(pin)
    raw = e.read(m.s.RAW, report["archive"], m.s.LIMIT, True)
    old = m.s.read(m.s.s.RESULT, cfg["sources"][str(m.s.s.RESULT)], m.s.SIZE)
    stock, _, _ = reference.stock(dict(recipe=m.recipe.load()))
    paths = list(m.prior.repairs.paths(e.stock().features))
    lab = m.factory(stock, paths, m.parents(old), m.edits(raw))
    index = list(m.index(lab))
    driver, body = reference.study.p.c.stock()
    if indexed.t.m.f.signature(driver) != lab.stock.driver.signature():
        raise ValueError("Wrong driver")
    atoms = bonds = 0
    for row in reversed(index) if reverse else index:
        key = row["root"], row["loss"], row["carbon_sha256"]
        _, wheel = lab.build(*key)
        check = body.build(lab.removed(*key))
        original = check.part
        if (
            not np.array_equal(wheel.numbers, original.atoms.numbers)
            or not np.array_equal(wheel.xyz, original.atoms.xyz)
            or not np.array_equal(wheel.bonds, original.bonds)
            or len(check.caps) != row["caps"]
            or check.checks["center_change_angstrom"] != row["center_change_A"]
            or indexed.t.m.f.signature(original) != row["follower_sha256"]
        ):
            raise ValueError("Different atom, bond, cap or center shift")
        atoms += row["atoms"]
        bonds += row["bonds"]
    return dict(
        protocol=m.s.PIN,
        search=digest(m.s.SEARCH),
        archive=digest(m.s.RAW),
        recipe=m.recipe.PIN,
        driver=lab.stock.driver.signature(),
        reader=digest(Path(m.__file__)),
        visits=sum(r["visits"] for r in index),
        unique=len(index),
        fingerprint=m.s.stamp(index),
        atoms=atoms,
        bonds=bonds,
        per_mass={str(m.s.formula(i)[-1]): sum(r["loss"] == i for r in index) for i in m.s.LOSSES},
    )


def history(d, h):
    stock, parts, recipe = reference.stock(d)
    raw = e.read(m.s.RAW, d["search"]["archive"], m.s.LIMIT, True)
    paths = list(m.prior.repairs.paths(d["library"]["features"]))
    roots = list(m.parents(d["parents"]))
    lab = m.factory(stock, paths, roots, m.edits(raw))
    repeat.search(d, h, lab, raw)
    blocks = [
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
        ("paths", "geometry", table(paths, earlier.PATH)),
        ("parents", "geometry", table(roots, ROOTS)),
        ("edits", "geometry", table(m.edits(raw), CHANGE)),
        ("wheels", "geometry", table(m.index(lab), WHEEL)),
        ("stages", "search", table(m.stages(raw), STAGE)),
        ("springs", "search", table(m.springs(raw), SPRING)),
        ("tickets", "search", table(m.tickets(d["votes"]), TICKET)),
        ("cases", "search", table(m.cases(d["questions"]), CASE)),
        ("forecasts", "search", table(m.forecasts(d["votes"]), FORECAST)),
    ]
    return lab, blocks


def records(d, group):
    path = Path("reports") / (m.PLANS[group] + ".json.gz")
    if path.is_symlink() or digest(path) != d[group]["raw"]:
        raise ValueError("Changed load archive")
    return base.compressed(path, 8_000_000)


def static(lab, d, h):
    held = records(d, "forces")
    result = repeat.evaluate(d, h, lab, held)
    yield "holds", "middle", table(repeat.base.trial_rows(held), reference.TRIAL)
    yield "loads", "middle", table(m.loads(result), reference.LOAD)


def groups(d, h, runner):
    control = m.s.START
    source = runner.setup(
        SimpleNamespace(phase="check", source=h["forces"], reference=h["earlier"])
    )
    env, panel = source[:2]
    raw = runner.protocol.RAW
    prior = runner.protocol.prior.RAW
    if (
        any(p.is_symlink() for p in (raw, prior))
        or digest(raw) != d["drive"]["archive"]
        or digest(prior) != d["earlier"]["archive"]
    ):
        raise ValueError("Changed drive archive")
    data = runner.drive.store.read(raw, runner.ARCHIVE)
    reference = runner.drive.store.read(prior, runner.prior.ARCHIVE)[control]
    if dict(**runner.assess(source, data), archive=digest(raw)) != d["drive"]:
        raise ValueError("Changed measured drive")
    for i, k in enumerate([control, *panel["measure"]]):
        yield dynamic.extract(
            env,
            runner.drive,
            m.role(k),
            d["drive"]["drawings"][k],
            runner.rule.MOUNT,
            data[k] if i else reference,
            64 * i,
        )


def make(runner):
    d, h, settings = plans()
    lab, tables = history(d, h)
    tables.insert(0, ("plans", "settings", settings))
    tables.extend(static(lab, d, h))
    tables.extend(dynamic.motions(groups(d, h, runner)))
    expected = repeat.dimensions(d)
    if (
        {(n, k) for n, k, _ in tables} != {(n, k) for n, parts in expected.items() for k in parts}
        or len(tables) != sum(map(len, expected.values()))
        or any(expected[n][k] != len(t) for n, k, t in tables)
    ):
        raise ValueError("Wrong split table sizes")
    return d, tables, expected


def prepare(dest, runner):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables, expected = make(runner)
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(CARD, "AtomPile Second Gears", "edits", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=expected,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, runner, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different study sources")
    db = m.evidence(folder, sha256=sha)
    d, tables, expected = make(runner)
    for name, part, table in tables:
        indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=expected, **details(), **m.replay(db))
