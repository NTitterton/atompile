"""Build the paired reward archive and compare it with a local or published copy."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import reward_pairs as m
from atompile import reward_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as original
from .body_archive import INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/reward-pairs.md")
RECEIPT = Path("reports/reward-pairs-dataset.json")
PROOF = Path("reports/reward-pairs-audit.json")
base, indexed, g, prior = original.base, original.indexed, original.g, original.prior
d, r, c = m.d, m.r, m.ballot
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in ("training", "fields", "answers", "results"))
MODS = tuple(
    dict.fromkeys(
        (*original.MODS, original, m, repeat, r, c, c.fit, c.paired, m.tally, r.e, r.prior)
    )
)
QUESTION = pa.schema(
    dict(
        id=TEXT, drawing=TEXT, x=INT, y=INT, designer=TEXT, prompt=TEXT, markers=pa.list_(TEXT, 16)
    )
)
MATRIX = pa.list_(pa.list_(LONG, 16), 16)
GAME = pa.schema(
    dict(
        id=TEXT,
        drawing=TEXT,
        coarse=MATRIX,
        fine=MATRIX,
        coarse_passed=pa.list_(INT, 16),
        fine_passed=pa.list_(INT, 16),
    )
)
MOVE = pa.schema(dict(id=TEXT, player=TEXT, answer=TEXT, probabilities=pa.list_(pa.int64())))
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


def tape(docs, key):
    if key not in ("fields", "answers", "results"):
        raise ValueError("Unexpected paired input")
    source = Path("reports") / (m.PLANS[key] + ".json.gz")
    answers = key == "answers"
    return d.read(
        source,
        docs[key]["raw" if answers else "archive"],
        c.paired.LIMIT if answers else r.MAX,
        packed=True,
    )


def scores(docs):
    """Recover the selected 3,840 coarse measurements from the full original ledger."""
    practice = docs["practice"]
    drawings = docs["plan"]["drafts"]["train"]
    source = r.tasks.load_rows(
        "train", docs["tasks"]["design"], docs["tasks"]["training"], drawings
    )
    return {w: source[w] for w in r.words(practice["drawings"], r.N)}


def training(docs, forms):
    screen = scores(docs)
    fine = tape(docs, "fields")
    if d.stamp(fine) != docs["fields"]["payload"]:
        raise ValueError("Different training measurements")
    yield (
        "coarse",
        "train",
        bounded((m.prior.screen(w, s) for w, s in screen.items()), original.TRIAL),
    )
    yield (
        "games",
        "train",
        bounded((m.payoff(i, q, screen, fine) for i, q in enumerate(forms)), GAME),
    )
    yield "trials", "train", bounded(records(fine, [d.REFERENCE, *screen]), original.REFINEMENT)


def records(raw, order):
    if len(order) != len(raw) or set(raw) != set(order):
        raise ValueError("Extra or missing test wheels")
    for wheel in order:
        if set(raw[wheel]) != set(r.STEPS):
            raise ValueError("Incomplete pair of fine grids")
        for step in r.STEPS:
            result = m.scores.Result.unpack(raw[wheel][step])
            yield dict(step=step, **m.prior.screen(wheel, result))


def evaluation(docs):
    answer = docs["answers"]
    x = c.paired.verify(
        answer["job"], docs["inputs"]["groups"], c.PLAYERS, tape(docs, "answers"), answer["checks"]
    )
    yield "readouts", "test", bounded(m.readout("test", x), original.OUTPUT)
    yield "moves", "test", bounded(m.moves(answer), MOVE)
    raw = tape(docs, "results")
    if d.stamp(raw) != docs["results"]["payload"]:
        raise ValueError("Different test observations")
    yield (
        "trials",
        "test",
        bounded(records(raw, answer["measurement"]["words"]), original.REFINEMENT),
    )


def counts(docs):
    return m.sizes(docs["results"]["unique"])


def make():
    docs, _, settings = plans()
    _, gear, cuts = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", gear),
        ("cuts", "geometry", cuts),
        ("starts", "settings", g.table(m.prior.starts(), original.START)),
    ]
    for split, name in (("train", "practice"), ("test", "questions")):
        rows = [
            m.question(split, i, q, docs["encoding"]["encoding"])
            for i, q in enumerate(docs[name]["drawings"])
        ]
        out.append(("questions", split, g.table(rows, QUESTION)))
    out.extend(training(docs, docs["practice"]["drawings"]))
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
        CARD, "AtomPile Reward Pairs", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
