"""Build or verify Shaft Windows from the three matched measurement panels."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import brake_design as io
from atompile import integrity
from atompile import shaft_windows as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import mount_archive as original
from . import mount_window as sim
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/shaft-windows.md")
RECEIPT = Path("reports/shaft-windows-dataset.json")
PROOF = Path("reports/shaft-windows-audit.json")
indexed, g = original.indexed, original.g
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in m.RAW)
MODS = tuple(dict.fromkeys((*original.MODS, original, m, m.prior, m.test, io, sim, sim.earlier)))
KEY = dict(drawing=TEXT, span_A=FLOAT, position=INT, direction=TEXT)
LAUNCH = pa.schema(
    dict(
        **KEY,
        step=TEXT,
        id=INT,
        seated=BOOL,
        passed=BOOL,
        steps=LONG,
        failed_window=INT,
        late_speed=pa.list_(FLOAT),
        faults=pa.list_(pa.list_(TEXT)),
        credit_eV=FLOAT,
        release_json=TEXT,
        record_json=TEXT,
        **{k: pa.list_(FLOAT) for k in m.SIGNALS},
    )
)
COVERAGE = pa.schema(
    dict(
        **KEY, earlier=BOOL, pattern=TEXT, passed=BOOL, work_eV=pa.list_(FLOAT, 3), credit_eV=FLOAT
    )
)
WINDOW = pa.schema(
    dict(
        drawing=TEXT,
        center_A=FLOAT,
        position=INT,
        direction=TEXT,
        spans_A=pa.list_(FLOAT, 5),
        passed=BOOL,
        patterns=pa.list_(TEXT, 5),
        credit_eV=pa.list_(FLOAT, 5),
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


def reference(archive, drawings):
    db = m.original.evidence(archive, sha256=m.test.MANIFEST)
    old, _, _, _ = m.prior.inputs(db)
    geometry = g.table(list(m.joined.rows(db, "rotors", "geometry")), indexed.ROTOR)
    parts = m.original.shapes(geometry.to_pylist(), drawings)
    starts = g.table(list(old.values()), original.reference.START)
    templates = m.template_map(starts.to_pylist(), parts, drawings)
    trials = []
    for start, trial, signal, _ in m.shaft.records(db, m.original.SPLIT):
        if start["arm"] == "step":
            continue
        key = m.prior.key(start)
        case = (key[0], m.test.KNOWN[key[1]], *key[2:], start["step"])
        release, raw = m.shaft.recover(trial, signal)
        trials.append(m.split(case, start, release, raw)[0])
    return geometry, starts, templates, g.table(trials, LAUNCH)


def additional(docs, templates, part):
    if part not in ("finer", "moved"):
        raise ValueError("Choose finer or moved")
    key = "finer" if part == "finer" else "result"
    study = m.prior if part == "finer" else m.test
    doc = docs[key]
    tape = io.read(study.RAW, doc["archive"], m.PARTS[part] * 124_000, packed=True)
    if m.stamp(tape) != doc["payload"]:
        raise ValueError("Changed trajectory file")
    rows = []
    for (case, _), r in zip(m.schedule(part), tape, strict=True):
        start = templates[m.source_key(case)]
        item = r["launch"]
        action = dict(source_id=start["id"], release=item["release"], raw=item["raw"])
        if part == "moved":
            action["settings"] = m.settings(start, case)
        m.same(r, dict(case=list(case if part == "moved" else m.prior.key(start)), launch=action))
        rows.append(m.split(case, start, item["release"], item["raw"])[0])
    return g.table(rows, LAUNCH)


def make(archive):
    docs, _, settings = plans()
    rotors, starts, templates, prior = reference(archive, docs["child"]["drawings"])
    trials = {"reference": prior, **{k: additional(docs, templates, k) for k in ("finer", "moved")}}
    scores = m.grade(templates, {k: v.to_pylist() for k, v in trials.items()}, docs)
    coverage = list(m.coverage(scores))
    tables = [
        ("plans", "settings", settings),
        ("rotors", "geometry", rotors),
        ("starts", "reference", starts),
        *(("launches", k, v) for k, v in trials.items()),
        ("coverage", "recorded", g.table(coverage, COVERAGE)),
        ("windows", "recorded", g.table(list(m.windows(coverage)), WINDOW)),
    ]
    if {(k, p): len(t) for k, p, t in tables} != {
        (k, p): n for k, v in m.COUNT.items() for p, n in v.items()
    }:
        raise ValueError("Wrong archive sizes")
    return docs, tables, m.COUNT


def simulate(parts, start, case):
    """Seat and drive one assembly from a verified template and a measured shaft spacing."""
    src = m.settings(start, case)
    return sim.run(parts, start, src)


def prepare(dest, archive):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables, expected = make(archive)
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Shaft Windows", "coverage", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=expected,
        card=digest(CARD),
        **details(),
    )


def check(folder, sha, archive, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different study sources")
    db = m.evidence(folder, sha256=sha)
    d, tables, expected = make(archive)
    for name, part, table in tables:
        indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=expected, **details(), **m.replay(db))
