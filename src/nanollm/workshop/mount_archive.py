"""Build Split Tolerance with complete drive signals and replayable atom positions."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import split_tolerance as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import indexed_archive as indexed
from . import light_archive as dynamic
from . import limit_rows as g
from . import shaft_archive as reference
from .body_archive import BOOL, FLOAT, INT, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/split-tolerance.md")
RECEIPT = Path("reports/split-tolerance-dataset.json")
PROOF = Path("reports/split-tolerance-audit.json")
RULES = ("split-mount",)
DOCS = RAW = tuple(m.PLANS[k] for k in m.RAW)
MODS = tuple(
    dict.fromkeys(
        (m, m.mount, m.mount.nominal, m.mount.light, dynamic, g, reference, *reference.MODULES)
    )
)
TOLERANCE = pa.schema(
    dict(
        drawing=TEXT,
        position=INT,
        direction=TEXT,
        **{arm: BOOL for arm in m.mount.PROFILES},
        complete=BOOL,
        min_work_eV=FLOAT,
        disagreed=INT,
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


def rotors(env, drawings):
    rows = [indexed.part("S8", env.pairs[m.mount.PARENT].driver)]
    for k in m.mount.WHEELS:
        pair = env.pairs[k]
        if indexed.part("S8", pair.driver) != rows[0]:
            raise ValueError("Different driver across assemblies")
        rows.append(indexed.part(k, pair.follower))
    m.shapes(rows, drawings)
    return g.table(rows, indexed.ROTOR)


def source(runner):
    setup = runner.setup("check")
    child = runner.d.store.read(m.mount.nominal.RAW, runner.sx.ARCHIVE)
    parent = runner.d.store.read(Path("reports/light-drive-evolved.json.gz"), runner.d.ARCHIVE)
    return setup, child[m.mount.CHILD] + parent


def extract(runner, env, data, keys):
    """Keep the reference first. Match launches by wheel, profile, index and direction."""
    rows = []
    marks = {k: {} for k in m.mount.WHEELS}
    ids = {}
    for key, item in zip(keys, data, strict=True):
        name, arm, j, step = key
        if tuple(item["key"]) != key or set(item["rows"]) != set(m.drive.DIRECTIONS):
            raise ValueError("Mismatched motion record")
        span, axial, _, _ = m.drive.location(name, arm, m.mount.INDEX)
        for direction in m.drive.DIRECTIONS:
            k = (*key, direction)
            pair, src = runner.d.common.fixture(env, name, j, step, direction, span, axial)
            setup = m.setting(len(rows), k, src, pair.follower.inertia, pair.driver.inertia)
            t, h, series, g1 = m.shaft.separate(
                setup, item["release"], item["rows"][direction], pair.follower.inertia
            )
            rows.append((setup, t, h, series))
            ids[k] = setup["id"]
            marks[name].setdefault((arm, j, direction), {})[step] = g1
    return rows, marks, ids


def make(runner):
    d, h, settings = plans()
    for k in m.RAW:
        path = Path("reports") / (m.PLANS[k] + ".json.gz")
        if path.is_symlink() or digest(path) != d[k]["archive"]:
            raise ValueError("Wrong raw motion archive")
    setup, nominal = source(runner)
    other = runner.d.store.read(m.mount.RAW, runner.LIMIT)
    if dict(**runner.assess(setup, other), archive=d["test"]["archive"]) != d["test"]:
        raise ValueError("Different drive comparison")
    ordered, marks, ids = extract(runner, setup[0], nominal + other, m.groups())
    comparison = m.mount.compare(marks)
    if any(d["test"][k] != v for k, v in comparison.items()):
        raise ValueError("Different matched start grades")
    paired = list(m.matches(marks, ids))
    tables = [
        ("plans", "settings", settings),
        ("rotors", "geometry", rotors(setup[0], d["child"]["drawings"])),
        *dynamic.motions([(ordered, paired)]),
        ("tolerance", m.SPLIT, g.table(list(m.tolerance(paired)), TOLERANCE)),
    ]
    if len(tables) != len(m.COUNT) or {k: {part: len(t)} for k, part, t in tables} != m.COUNT:
        raise ValueError("Wrong measurement inventory")
    return d, tables, m.COUNT


def simulate(parts, start):
    """Apply this wheel's measured inertia on its inherited drive fixture."""
    name = start["drawing"]
    if name not in m.mount.WHEELS:
        raise ValueError("Unknown split wheel")
    key = (name, start["arm"], start["position"], start["step"], start["direction"])
    src = json.loads(start["settings_json"])
    if m.setting(start["id"], key, src, m.polar(parts[name]), m.polar(parts["S8"])) != start:
        raise ValueError("Changed measurement inputs")
    fixture = m.drive.TARGET
    return reference.simulate(
        {"S8": parts["S8"], fixture: parts[name]},
        dict(start, drawing=fixture),
        {fixture: m.mount.INDEX[name]},
    )


def prepare(dest, runner):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables, expected = make(runner)
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Split Tolerance", "tolerance", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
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
