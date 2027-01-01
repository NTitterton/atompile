"""Make the matched contact trials and their original measurements independently reusable."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import contact_checks as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as tables
from . import opposite_teeth as movement
from . import tolerance_archive as old
from .body_archive import BOOL, FLOAT, INT, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/contact-checks.md")
RECEIPT = Path("reports/contact-checks-dataset.json")
PROOF = Path("reports/contact-checks-audit.json")
base, indexed, g = tables.base, tables.indexed, tables.g
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in (*m.bt.RAW, *m.FRESH))
MODS = tuple(dict.fromkeys((*old.MODS, old, m, m.teeth, m.gains, m.steps, movement)))
LAUNCH = pa.schema([*old.LAUNCH, pa.field("closest_tooth", INT), pa.field("closest_record", TEXT)])
MATCHED = pa.schema(
    dict(
        role=TEXT,
        drawing=TEXT,
        start=INT,
        brake_pN_nm=FLOAT,
        opening=INT,
        drive=TEXT,
        condition=TEXT,
        steps_fs=pa.list_(FLOAT),
        passes=pa.list_(BOOL),
        pattern=TEXT,
        changes=INT,
        all_pass=BOOL,
        any_pass=BOOL,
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


def references(docs, fixed):
    """Retain the old masks for cohort selection and only the matching old trajectories."""
    raw = old.groups(docs)
    coverage = list(m.bt.coverage(m.bt.streams(raw, docs, fixed)))
    m.expect(m.d.stamp(coverage), docs["steps"]["coverage"])
    disputed, complete = m.candidates(coverage)
    selected = set(disputed + complete)
    prior = {}
    for group in raw:
        for sample in m.bt.labels(group, fixed, docs["service"]):
            w, i, b = sample["drawing"], sample["start"], sample["brake_pN_nm"]
            if (sample["role"], i, m.loads.LOADS.index(b)) in selected:
                key = (w, i, b, group["key"][0])
                if key in prior:
                    raise ValueError("Repeated reference launch")
                prior[key] = dict(**sample, closest_record=None, closest_tooth=None)
    if len(prior) != 1980:
        raise ValueError("Incomplete earlier contact records")
    return coverage, prior


def local_designs(groups, fixed, extra):
    drawn = dict(fixed)
    for name in groups["shared"]:
        drawn[name] = movement.outline(name)[1]
    for name in groups["opposite"]:
        drawn[name] = extra[name]
    return drawn


def measurements(docs, order, prior, moments):
    data = {}
    for k, limit in zip(m.FRESH, (28, 16, 12), strict=True):
        path = sources()[m.PLANS[k] + ".json"].with_suffix(".json.gz")
        pin = digest(path) if k == "shared" else docs[k]["archive"]
        data[k] = m.d.read(path, pin, limit * 1_000_000, packed=True)
    observations = {}

    def add(key, role, result, closest=None):
        word, i, b, t = key
        if key in observations:
            raise ValueError("Duplicate measurement")
        observations[key] = m.variant(
            word, role, i, b, t, result, moments[word], docs["service"], nearest=closest
        )

    for word, rows in data["opposite"].items():
        for sample in rows:
            j, opening, t = sample["key"]
            nearest = {k: sample[k] for k in ("minimum", "closest", "variable_tooth")}
            add((word, opening * 8 + 3, m.teeth.LOADS[j], t), "opposite", sample["result"], nearest)
    for word, i, *launches in data["shared"]:
        for t, sample in zip(m.gains.FINE, launches, strict=True):
            add((word, i, 925, t), "shared", sample["result"])
    for row in data["steps"]:
        role, i, j, t = row["key"]
        add((m.bt.NAMES[role], i, m.loads.LOADS[j], t), role, row["result"])
    if observations.keys() & prior.keys():
        raise ValueError("Reference and new runs overlap")
    out = {**observations, **prior}
    if set(out) != {k for g in order.values() for k in g}:
        raise ValueError("Unmatched launch inventory")
    for key, record in prior.items():
        w, i, b, t = key
        expect = m.variant(
            w, record["role"], i, b, t, json.loads(record["record"]), moments[w], docs["service"]
        )
        m.expect(record, expect)
    return out


def make():
    docs, h, settings = plans()
    fixed = m.require(docs, h)
    groups = m.families(docs["move_plan"], docs["gain_plan"])
    drawn = local_designs(groups, fixed, docs["opposite"]["drawings"])
    lab, parts, cut = tables.prior.stock()
    coverage, prior = references(docs, fixed)
    order = m.schedule(docs, coverage)
    moments = {w: v["moment_Da_A2"] for w, v in drawn.items()}
    lookup = measurements(docs, order, prior, moments)
    m.expect(m.checks(docs, coverage, order, lookup), m.overview(docs))
    blocks = {k: [] for k in m.NAMES}
    for k, item in m.groupings(coverage, order, lookup):
        blocks[k].append(item)
    items = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
        ("starts", "settings", g.table(m.bt.gear.starts(), tables.START)),
        ("wheels", "geometry", g.table(m.wheels(lab, groups, drawn), old.WHEEL)),
        ("coverage", "reference", g.table(coverage, old.COVERAGE)),
    ]
    for name in m.NAMES:
        items.append(("matched", name, g.table(blocks[name], MATCHED)))
    for name, keys in order.items():
        items.append(("launches", name, tables.bounded((lookup[k] for k in keys), LAUNCH)))
    if len(items) != sum(map(len, m.COUNT.values())) or any(
        m.COUNT[k][s] != len(t) for k, s, t in items
    ):
        raise ValueError("Unexpected table sizes")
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
        CARD, "AtomPile Contact Checks", "matched", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
