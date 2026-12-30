"""Pack the full one-tooth neighborhoods and the two follow-up tests."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import start_repairs as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import indexed_archive as indexed
from . import launch_contact as direct
from .body_archive import BOOL, INT, TEXT, encoded

fine, io = direct.fine, direct.io
p, s = fine.p, io.search
g, base = indexed.g, indexed.base
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/start-repairs.md")
RECEIPT = Path("reports/start-repairs-dataset.json")
PROOF = Path("reports/start-repairs-audit.json")
RULES = ("five-loads", "launch-repair")
DOCS = (
    "launch-repair-plan",
    "launch-training",
    "launch-tokens",
    "launch-fit",
    "launch-picks",
    "launch-transfer",
    "launch-repair",
    "launch-refinement",
    "launch-contact",
    "tooth-motion",
    "motion-trials",
    "motion-proposals",
)
RAW = (
    "launch-training",
    "launch-transfer",
    "launch-repair",
    "launch-scores",
    "launch-refinement",
    "launch-contact",
    "tooth-motion",
    "motion-trials",
)
MODS = (
    m,
    m.real,
    m.fine,
    m.grade,
    m.c,
    m.c.raw,
    m.c.a,
    m.g,
    m.s,
    m.launches,
    m.real.motion,
    m.real.old,
    m.real.old.g,
    m.real.old.g.brake,
    m.joined,
    m.joined.st,
    m.joined.st.atoms,
    direct,
    fine,
    p,
    p.audit,
    p.r,
    p.enc,
    io,
    s,
    s.x,
    s.src,
    direct.previous,
    direct.m,
    direct.m.p,
    direct.m.f,
    direct.m.common,
    direct.m.c,
    indexed,
    g,
    g.earlier,
    indexed.earlier,
    base,
)
REQUEST = pa.schema(
    dict(id=INT, draft=TEXT, prompt=TEXT, initial=INT, passed=pa.list_(BOOL, m.s.N))
)
MASK = dict(passed=TEXT, reserve=TEXT, trace=TEXT)
TRIAL = pa.schema(
    dict(
        id=INT,
        action=INT,
        word=TEXT,
        tooth=INT,
        cut=INT,
        **MASK,
        initial=INT,
        proposal=INT,
        change=INT,
        gain=INT,
        added=INT,
        lost=INT,
        by_type=pa.list_(INT, 8),
        teacher=BOOL,
    )
)
DECISION = pa.schema(
    dict(
        id=INT,
        draft=TEXT,
        player=TEXT,
        tester=BOOL,
        choice=INT,
        word=TEXT,
        tooth=INT,
        cut=INT,
        logits=pa.list_(pa.float32()),
    )
)
KEY = pa.schema({k: v for k, v in indexed.KEY.items() if k != "word"})
REFINEMENT = pa.schema(
    dict(id=INT, word=TEXT, panel=TEXT, **MASK, count=INT, draft=BOOL, table=BOOL, ensemble=BOOL)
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
    m.check(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def restore():
    note, (panel, _, starting), logp = p.locked(digest(p.PICKS))
    again, _, answers = io.archive("answers", note["plan"], digest(p.PICKS), "check")
    if again != panel:
        raise ValueError("Different starting questions")
    _, rows = m.grade.evaluate(panel, starting, answers, note, logp)
    if digest(fine.TRIALS) != s.load(fine.SCORES)["details"] or io.encode(
        s.raw(fine.TRIALS, 3_000_000)
    ) != io.encode(rows):
        raise ValueError("Changed recorded comparison")
    games = {}
    for part in m.g.PARTS:
        for j, i in enumerate(m.g.panel_ids(part)):
            games[i] = m.Game(part, j, m.g.draft(panel, i), (*starting[i], *answers.get(i, [])))
    if m.panels(games) != (starting, answers):
        raise ValueError("Changed ordering of trials")
    return games


def ballots(part, games, note, scores):
    for i in m.g.panel_ids(part):
        j = i - m.g.TRAIN
        for who in m.SEATS:
            logits = scores[who][j] if who in m.c.PLAYERS else None
            yield m.decision(games[i].draft, j, who, note, logits)


def questions(part, games):
    for i in m.g.panel_ids(part):
        yield games[i].task


def trials(part, games):
    for i in m.g.panel_ids(part):
        row = games[i]
        yield from m.trials(i, row.draft, row.measurements)


def rotors(drawings):
    driver = None
    for word, spec in sorted(drawings.items()):
        gear, desc = direct.m.p.assembly(word)
        if encoded(desc) != encoded(spec):
            raise ValueError("Different drawing identity")
        if driver is None:
            driver = indexed.part("S8", gear.driver)
            yield driver
        if driver["sha256"] != direct.m.f.signature(gear.driver):
            raise ValueError("Changed driver")
        yield indexed.part(word, gear.follower)


def collect(info):
    names = sorted(info["drawings"])
    grouped = {}
    sources = {
        "fresh": direct.RAW,
        "control": direct.m.LAUNCHES,
        "nominees": direct.previous.RECORDS,
    }
    for label, path in sources.items():
        subset = info["assignments"][label]
        expected = set(m.real.old.cases(subset))
        for row in direct.m.common.read(path, direct.m.common.LIMIT):
            key = tuple(row["key"])
            if key[2] in subset:
                if key in grouped or key not in expected:
                    raise ValueError("Unexpected repeated direct case")
                grouped[key] = row
                expected.remove(key)
        if expected:
            raise ValueError("Unrecorded direct case")
    if set(grouped) != set(m.real.old.cases(names)):
        raise ValueError("Different direct roster")
    return [grouped[k] for k in m.real.old.cases(names)]


def counts(d):
    return m.sizes(len(d["direct"]["drawings"]), d["refined"]["drawings"])


def make():
    d, h, settings = plans()
    games = restore()
    scores = s.raw(p.LOGITS, p.LIMIT)
    out = [("plans", "settings", settings)]
    keys = (m.launches.key_data(i) for i in range(m.s.N))
    out.append(("starts", "settings", g.table(keys, KEY)))
    for part in m.g.PARTS:
        out.append(("requests", part, g.table(questions(part, games), REQUEST)))
        out.append(("trials", part, g.table(trials(part, games), TRIAL)))
    for part in m.WITH_CHOICES:
        out.append(
            ("decisions", part, g.table(ballots(part, games, d["choices"], scores), DECISION))
        )
    fine.archive("check", h["choices"], h["result"], None, 0)
    direct.archive("check", None, h["choices"], digest(direct.previous.SUMMARY), h["refined"], 0)
    cases = m.fine.requested(d["plan"], d["choices"])
    records = s.raw(fine.RAW, fine.LIMIT)
    out.append(("refinements", "proposed", g.table(m.refinement_rows(cases, records), REFINEMENT)))
    drawings = d["direct"]["drawings"]
    groups = collect(d["direct"])
    hits = m.real.motion.matrix(drawings, d["service"], groups)
    out.append(("rotors", "geometry", g.table(rotors(drawings), indexed.ROTOR)))
    out.append(("launches", "direct", g.table(m.launches.start_rows(groups, hits), indexed.LAUNCH)))
    if len(out) != sum(map(len, counts(d).values())) or any(
        counts(d)[name][part] != len(tab) for name, part, tab in out
    ):
        raise ValueError("Wrong table counts")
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
        CARD, "AtomPile Start Repairs", "requests", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
