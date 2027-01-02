"""Produce and audit the portable Gap Repairs edition of AtomPile."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from atompile import gap_repairs as m
from atompile import gap_replay as repeat
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import cut_archive as reference
from . import indexed_archive as indexed
from . import light_archive as dynamic
from . import limit_rows as g
from . import second_archive as previous
from . import support_archive as earlier
from .body_archive import FLOAT, INT, LONG, TEXT

e = m.e
NAME = m.NAME
GEOMETRY = Path("reports/gap-repairs-geometry.json")
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/gap-repairs.md")
RECEIPT = Path("reports/gap-repairs-dataset.json")
PROOF = Path("reports/gap-repairs-audit.json")
MODS = tuple(
    dict.fromkeys(
        (m, repeat, m.s, m.contest, repeat.motion, repeat.motion.force, previous, *previous.MODS)
    )
)
table = reference.table
ROOTS = previous.ROOTS
SITES = previous.SITES
EARLIER = pa.schema(dict(**previous.VISIT, carbon_sha256=TEXT, measured=pa.bool_()))
POSITION = dict(group=TEXT, turn=INT)
CHANGE = pa.schema(
    dict(
        root=TEXT,
        **POSITION,
        parent=TEXT,
        remove=SITES,
        fill=SITES,
        carbon_sha256=TEXT,
        caps=INT,
        center_change_A=FLOAT,
        seen_spring=pa.bool_(),
    )
)
WHEEL = pa.schema(
    dict(
        **POSITION,
        drawing=TEXT,
        carbon_sha256=TEXT,
        follower_sha256=TEXT,
        mass_mDa=LONG,
        atoms=LONG,
        bonds=LONG,
        caps=INT,
        center_change_A=FLOAT,
    )
)
SPRING = pa.schema(dict(**POSITION, carbon_sha256=TEXT, k_A2=pa.list_(FLOAT), margin=pa.int64()))
TICKET = pa.schema(dict(**POSITION, method=TEXT, drawing=TEXT, carbon_sha256=TEXT))
CASE = pa.schema(
    dict(
        **POSITION,
        drawing=TEXT,
        carbon_sha256=TEXT,
        margin=pa.int64(),
        input_index=INT,
        mass_mDa=LONG,
        nominal_pN_nm=INT,
        estimate_udeg=pa.list_(LONG),
    )
)
FORECAST = previous.FORECAST


def active():
    """Include a drive only if the published load test selected a qualified gear."""
    actual = m.s.RESULT
    if actual.is_symlink() or not actual.is_file():
        raise ValueError("Missing force report")
    report = m.s.read(actual, digest(actual), m.s.SIZE)
    if report["protocol"] != m.s.PIN:
        raise ValueError("Wrong gap study")
    return {**m.PLANS, **(m.DRIVE if report["decision"]["selected"] is not None else {})}


def sources():
    return {
        **{
            k + ".json": Path("configs" if k.startswith("rules-") else "reports")
            / (k.removeprefix("rules-") + ".json")
            for k in active().values()
        },
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def details():
    raw = ["second-split-search", "two-atoms-search", "two-atoms"]
    if "drive" in active():
        raw.extend(m.DRIVE.values())
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={v.__name__: digest(Path(v.__file__)) for v in MODS},
        raw={k + ".json.gz": digest(Path("reports") / (k + ".json.gz")) for k in raw},
    )


def plans():
    items = []
    files = sources()
    for name, file in active().items():
        path = files[file + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing plans")
        items.append(dict(name=name, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {r["name"]: json.loads(r["content"]) for r in items}
    pins = {r["name"]: r["sha256"] for r in items}
    repeat.require(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def old_search():
    """Verify membership in the earlier 3,395 proposals independently of future force outcomes."""
    cfg = m.s.settings()
    old = m.s.s
    raw = old.read(old.RAW, cfg["sources"][str(old.RAW)], old.LIMIT, True)
    return raw


def verify_geometry(pin, reverse=False):
    """Rebuild every edit using two readers without looking at its signed forces."""
    config = m.s.settings()
    report = m.s.locked(pin)
    menu = m.s.read(m.s.MENU, report["menus"], m.s.SIZE)
    old = m.s.read(m.s.s.RESULT, config["sources"][str(m.s.s.RESULT)], m.s.SIZE)
    benchmark = m.s.read(m.s.s.s.RESULT, config["sources"][str(m.s.s.s.RESULT)], m.s.SIZE)
    stock, _, _ = reference.stock(dict(recipe=m.recipe.load()))
    paths = list(m.prior.repairs.paths(e.stock().features))
    lab = m.factory(
        stock, paths, m.parents(benchmark, old), m.previous(old_search(), old), m.edits(menu)
    )
    index = list(m.index(lab))
    driver, body = reference.study.p.c.stock()
    if indexed.t.m.f.signature(driver) != lab.stock.driver.signature():
        raise ValueError("Different driver")
    atoms = bonds = 0
    for row in reversed(index) if reverse else index:
        name = row["drawing"]
        _, wheel = lab.named(name)
        check = body.build(lab.removed(name))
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
        visits=len(index),
        unique=len(index),
        fingerprint=m.s.stamp(index),
        atoms=atoms,
        bonds=bonds,
        per_mass={str(m.s.formula(i)[-1]): sum(r["group"] == i for r in index) for i in m.s.GROUPS},
    )


def history(d, h):
    stock, parts, recipe = reference.stock(d)
    raw = e.read(m.s.RAW, d["search"]["archive"], m.s.LIMIT, True)
    paths = list(m.prior.repairs.paths(d["library"]["features"]))
    roots = list(m.parents(d["benchmark"], d["parents"]))
    known = list(m.previous(old_search(), d["parents"]))
    lab = m.factory(stock, paths, roots, known, m.edits(d["menus"]))
    repeat.search(d, h, lab, known, raw)
    blocks = [
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
        ("paths", "geometry", table(paths, earlier.PATH)),
        ("parents", "geometry", table(roots, ROOTS)),
        ("earlier", "geometry", table(known, EARLIER)),
        ("edits", "geometry", table(m.edits(d["menus"]), CHANGE)),
        ("wheels", "geometry", table(m.index(lab), WHEEL)),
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
    return base.compressed(path, 24_000_000)


def static(lab, d, h):
    held = records(d, "forces")
    result = repeat.evaluate(d, h, lab, held)
    yield "holds", "middle", table(repeat.base.trial_rows(held), reference.TRIAL)
    yield "loads", "middle", table(m.loads(result), reference.LOAD)


def groups(d, h, runner):
    control = m.REFERENCE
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
    if "drive" in d:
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
    pkg.finish(CARD, "AtomPile Gap Repairs", "edits", {k: turn_live.CAD[k] for k in ("S8", "H16")})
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
    if m.joined.documents(db, m.layout(db))[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=expected, **details(), **m.replay(db))
