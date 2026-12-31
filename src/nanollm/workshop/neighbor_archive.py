"""Archive the new one-tooth trials, decisions and direct trajectories for offline scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import neighbor_games as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import neighbor_contacts as direct
from . import neighbor_players as player
from . import start_archive as prior
from .body_archive import BOOL, INT, TEXT

fine, io = direct.fine, player.trials
g, indexed, base, s = prior.g, prior.indexed, prior.base, prior.s
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/neighbor-repairs.md")
RECEIPT = Path("reports/neighbor-repairs-dataset.json")
PROOF = Path("reports/neighbor-repairs-audit.json")
RULES = ("five-loads", "neighbor-repairs")
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = (
    "neighbor-initial",
    "neighbor-choices",
    "neighbor-alternatives",
    "neighbor-results",
    "neighbor-steps",
    "neighbor-contacts",
    "motion-search",
    "launch-training",
)
MODS = tuple(
    dict.fromkeys(
        [
            m,
            m.direct,
            m.fine,
            m.assessment,
            m.m,
            m.panel,
            m.panel.model,
            direct,
            fine,
            player,
            player.audit,
            player.r,
            io,
            prior,
            *prior.MODS,
        ]
    )
)
INTERACTION = pa.schema(
    dict(
        index=INT,
        tooth=INT,
        other=INT,
        component=INT,
        second=INT,
        weight=pa.int64(),
        scale=pa.int64(),
    )
)
EXCLUDED = pa.schema(dict(index=INT, word=TEXT))
REFINEMENT = pa.schema(
    dict(
        id=INT,
        word=TEXT,
        panel=TEXT,
        **prior.MASK,
        count=INT,
        draft=BOOL,
        table=BOOL,
        neighbors=BOOL,
        corrected=BOOL,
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
    m.check(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def restore(d, h):
    if io.manifest() != d["plan"]:
        raise ValueError("Different drawing order or draw criteria")
    plan, initial, note, _, _ = m.assessment.submission(h["choices"])
    if plan != d["plan"] or note != d["choices"]:
        raise ValueError("Changed drawing plan or attached proposals")
    _, answers = m.assessment.observations("alternatives", plan, h["plan"], h["choices"])
    games = [
        m.Game(i, word, (*a, *b))
        for i, (word, a, b) in enumerate(zip(plan["drafts"], initial, answers, strict=True))
    ]
    data = m.assessment.archive(player.LOGITS, note["logits"], player.LIMIT)
    result, raw = m.assessment.grade(h["choices"], h["measurements"])
    if {**result, "archive": digest(m.assessment.DETAIL)} != d["result"] or m.assessment.encode(
        m.assessment.archive(m.assessment.DETAIL, d["result"]["archive"], m.assessment.DETAIL_LIMIT)
    ) != raw:
        raise ValueError("Different primary comparison or failed checks")
    return games, data


def ballots(games, note, case, raw):
    moves = m.choices(note, case)
    for job in games:
        for name in m.SEATS:
            values = raw[name][job.index] if name in m.m.RAW else None
            yield m.decision(job.index, job.draft, name, moves, values)


def trials(games):
    for row in games:
        yield from m.history.trials(m.number(row.index), row.draft, row.measurements)


def excluded():
    groups = s.raw(s.TAPE, s.LIMIT)
    words = [w for block in groups[: m.s.ROUNDS + 1] for w, _ in block]
    unbalanced = sorted(s.previous.excluded())
    for split, items in (("search", words), ("balance", [m.s.name(int(j)) for j in unbalanced])):
        yield (
            "excluded",
            split,
            g.table((dict(index=i, word=w) for i, w in enumerate(items)), EXCLUDED),
        )


def counts(d):
    return m.sizes(len(d["direct"]["drawings"]), d["refined"]["drawings"])


def make():
    d, h, settings = plans()
    games, raw = restore(d, h)
    out = [("plans", "settings", settings)]
    keys = (m.launches.key_data(i) for i in range(m.s.N))
    out.append(("starts", "settings", g.table(keys, prior.KEY)))
    out.extend(excluded())
    weights = d["development"]["weights"]["neighbors"]
    out.append(("interactions", "fit", g.table(m.coefficients(weights), INTERACTION)))
    out.append(("requests", "test", g.table((job.task for job in games), prior.REQUEST)))
    out.append(("trials", "test", g.table(trials(games), prior.TRIAL)))
    for case in m.m.CASES:
        out.append(
            (
                "decisions",
                case,
                g.table(ballots(games, d["choices"], case, raw[case]), prior.DECISION),
            )
        )
    fine.archive("check", h["choices"], h["result"], None, 0)
    direct.archive("check", None, h["choices"], h["refined"], 0)
    cases = m.fine.requested(d["plan"]["drafts"], d["choices"])
    records = s.raw(fine.RAW, fine.LIMIT)
    out.append(("refinements", "proposed", g.table(m.refinement_rows(cases, records), REFINEMENT)))
    drawings = d["direct"]["drawings"]
    groups = direct.m.common.read(direct.RAW, direct.m.common.LIMIT)
    hits = m.direct.motion.matrix(drawings, d["service"], groups)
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
        CARD, "AtomPile Neighbor Repairs", "requests", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
