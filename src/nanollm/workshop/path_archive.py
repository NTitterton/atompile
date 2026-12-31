"""Pack three-attempt repair paths with the evidence available at each decision."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import repair_paths as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import neighbor_archive as older
from . import repair_checks as direct
from .body_archive import BOOL, INT, TEXT

grade = direct.grade
io = grade.t
prior, indexed, base, g, s = older.prior, older.indexed, older.base, older.g, older.s
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/repair-paths.md")
RECEIPT = Path("reports/repair-paths-dataset.json")
PROOF = Path("reports/repair-paths-audit.json")
RULES = ("five-loads", "three-repairs")
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = (
    *(name for name in DOCS if name.startswith("three-repairs") and name != "three-repairs-plan"),
    "motion-search",
    "launch-training",
)
MODS = tuple(
    dict.fromkeys(
        [
            m,
            m.order,
            m.order.c,
            m.checks,
            m.score,
            m.x,
            m.x.previous,
            direct,
            grade,
            io,
            older,
            *older.MODS,
        ]
    )
)
EXCLUDED = pa.schema(dict(index=pa.int32(), word=TEXT))
ATTEMPT = pa.schema(
    dict(
        id=INT,
        policy=TEXT,
        turn=INT,
        draft=TEXT,
        prompt=TEXT,
        tooth=INT,
        cut=INT,
        parent_passed=TEXT,
        target_passed=TEXT,
        parent=TEXT,
        eligible=TEXT,
        action=INT,
        target=TEXT,
        gain=INT,
        loss=INT,
        accepted=BOOL,
        starts=INT,
        installed=TEXT,
    )
)
OBSERVATION = pa.schema(dict(turn=INT, word=TEXT, **prior.MASK, starts=INT))
OPENING = pa.schema(
    dict(
        id=INT,
        draft=TEXT,
        turn=INT,
        policy=TEXT,
        current=TEXT,
        eligible=TEXT,
        prompt=TEXT,
        passed=TEXT,
        source=INT,
        offset=INT,
    )
)
PREDICTION = pa.schema(dict(turn=INT, word=TEXT, player=TEXT, logits=pa.list_(pa.float32())))
REFINEMENT = pa.schema(dict(word=TEXT, panel=TEXT, **prior.MASK, starts=INT))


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
    m.validate(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def attempts(d, h):
    plan, blocked = io.manifest()
    result, state = grade.recorded(h["result"])
    drafts, paths, _ = grade.cases(state)
    if plan != d["plan"] or result != d["result"] or blocked != state.banned:
        raise ValueError("Unexpected observations or summary")
    return blocked, drafts, paths, state.seen


def screens():
    for turn in m.x.STAGES:
        for w, raw in s.raw(m.x.nominal(turn, raw=True), io.LIMIT):
            yield m.outcome(turn, w, raw)


def decisions(d, drafts, paths, seen):
    coefficients = m.previous.coefficients(d["development"]["weights"]["neighbors"])
    yield "interactions", "fit", g.table(coefficients, older.INTERACTION)
    locations = m.positions(d)
    for turn in m.x.ROUNDS:
        data = s.raw(m.x.nominal(turn, True, True), io.SCORES)
        inputs = m.opening_rows(turn, drafts, paths, seen, locations)
        raw = m.prediction_rows(turn, d[f"moves{turn}"]["words"], data)
        yield "openings", m.ROUND[turn], g.table(inputs, OPENING)
        yield "predictions", m.ROUND[turn], g.table(raw, PREDICTION)


def excluded(blocked):
    for split, names in (
        ("rotations", sorted(blocked.classes)),
        ("balance", [m.s.name(i) for i in sorted(blocked.unbalanced)]),
    ):
        tab = g.table((dict(index=i, word=w) for i, w in enumerate(names)), EXCLUDED)
        yield "excluded", split, tab


def counts(d):
    return m.sizes(len(d["direct"]["drawings"]))


def make():
    d, h, settings = plans()
    blocked, drafts, paths, seen = attempts(d, h)
    out = [("plans", "settings", settings)]
    out.extend(excluded(blocked))
    inputs = (m.history.request(m.number(i), w, seen[w]) for i, w in enumerate(drafts))
    keys = (m.launches.key_data(i) for i in range(m.s.N))
    out.append(("starts", "settings", g.table(keys, prior.KEY)))
    out.append(("requests", "test", g.table(inputs, prior.REQUEST)))
    out.append(("attempts", "test", g.table(m.attempt_rows(drafts, paths, seen), ATTEMPT)))
    out.append(("outcomes", "screen", g.table(screens(), OBSERVATION)))
    out.extend(decisions(d, drafts, paths, seen))
    _, exact = direct.archive_fields("check", None, h["result"], None)
    direct.archive_forces("check", None, h["result"], None, h["fine"])
    out.append(("refinements", "proposed", g.table(m.refinement_rows(exact), REFINEMENT)))
    drawings = d["direct"]["drawings"]
    groups = direct.m.common.read(direct.raw(direct.FORCES), direct.m.common.LIMIT)
    hits = m.checks.direct.motion.matrix(drawings, d["service"], groups)
    out.append(("rotors", "geometry", g.table(prior.rotors(drawings), indexed.ROTOR)))
    out.append(("launches", "direct", g.table(m.launches.start_rows(groups, hits), indexed.LAUNCH)))
    if len(out) != sum(map(len, counts(d).values())) or any(
        counts(d)[name][part] != len(tab) for name, part, tab in out
    ):
        raise ValueError("Different question or measurement counts")
    return d, out


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    d, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = counts(d)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Repair Paths", "requests", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
    return dict(dataset=sha, counts=counts(d), **details(), **m.replay(db))
