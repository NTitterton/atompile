"""Bundle shared practice games, both presentations and the measured test submissions."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import context_replay as repeat
from atompile import cut_contexts as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as original
from . import reward_archive as paired
from .body_archive import TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/cut-contexts.md")
RECEIPT = Path("reports/cut-contexts-dataset.json")
PROOF = Path("reports/cut-contexts-audit.json")
base, indexed, g, prior = original.base, original.indexed, original.g, original.prior
d, r, c = m.d, m.r, m.ballot
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in ("training", "results", "votes", "comparison"))
MODS = tuple(dict.fromkeys((*paired.MODS, paired, m, repeat, m.o, c, m.tally, m.o.fine, r.tasks)))
QUESTION = pa.schema([*paired.QUESTION, pa.field("view", TEXT)])
OUTPUT = pa.schema([*original.OUTPUT, pa.field("view", TEXT)])
MOVE = paired.MOVE
bounded = original.bounded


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


def forms(docs):
    return dict(train=docs["plan"]["drafts"]["train"], test=docs["questions"]["drawings"])


def practice(docs):
    return r.tasks.load_rows(
        "train", docs["tasks"]["design"], docs["tasks"]["training"], forms(docs)["train"]
    )


def questions(docs, split, rows):
    for i, drawing in enumerate(rows):
        for view in m.VIEWS:
            yield m.question(split, i, drawing, docs["outer"]["encoding"], view)


def games(drawings, records):
    rows = (m.prior.payoff("train", i, q, records) for i, q in enumerate(drawings))
    return bounded(rows, original.GAME)


def tape(docs, key):
    if key not in ("votes", "comparison"):
        raise ValueError("Unexpected outer input")
    votes = key == "votes"
    return d.read(
        Path("reports") / (m.PLANS[key] + ".json.gz"),
        docs[key]["raw" if votes else "archive"],
        c.paired.LIMIT if votes else r.MAX,
        packed=True,
    )


def readouts(docs):
    votes = docs["votes"]
    test = forms(docs)["test"]
    raw = tape(docs, "votes")
    if set(raw) != set(m.VIEWS):
        raise ValueError("Incorrect view inventory")
    for view in m.VIEWS:
        groups = c.inputs(docs["tokens"], view, test)
        x = c.paired.verify(
            votes["jobs"][view], groups, c.PLAYERS, raw[view], votes["checks"][view]
        )
        yield from m.readout(view, x)


def evaluation(docs):
    yield "readouts", "test", bounded(readouts(docs), OUTPUT)
    yield "moves", "test", bounded(m.moves(docs), MOVE)
    reference = paired.tape(docs, "results")
    if d.stamp(reference) != docs["results"]["payload"]:
        raise ValueError("Different reference test")
    rows = m.tally.joined(docs["union"], tape(docs, "comparison"), reference)
    if d.stamp(rows) != docs["comparison"]["payload"]:
        raise ValueError("Different combined test")
    yield (
        "trials",
        "test",
        bounded(paired.records(rows, docs["union"]["ledger"]["words"]), original.REFINEMENT),
    )


def counts(docs):
    return m.sizes(docs["comparison"]["unique"])


def make():
    docs, _, settings = plans()
    _, gear, cuts = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", gear),
        ("cuts", "geometry", cuts),
        ("starts", "settings", g.table(m.prior.starts(), original.START)),
    ]
    slates = forms(docs)
    for split, rows in slates.items():
        out.append(("questions", split, bounded(questions(docs, split, rows), QUESTION)))
    out.append(("games", "train", games(slates["train"], practice(docs))))
    out.extend(evaluation(docs))
    limit = counts(docs)
    if (
        len(out) != sum(map(len, limit.values()))
        or len({(k, s) for k, s, _ in out}) != len(out)
        or any(len(t) != limit[k][s] for k, s, t in out)
    ):
        raise ValueError("Unmatched table sizes")
    return docs, out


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
        CARD, "AtomPile Cut Contexts", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
