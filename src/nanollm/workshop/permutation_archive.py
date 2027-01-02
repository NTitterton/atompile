"""Build the shuffled cut archive and compare it with a local or published copy."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import cut_permutations as m
from atompile import integrity
from atompile import permutation_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as original
from .body_archive import INT, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/cut-permutations.md")
RECEIPT = Path("reports/cut-permutations-dataset.json")
PROOF = Path("reports/cut-permutations-audit.json")
base, indexed, g, prior = original.base, original.indexed, original.g, original.prior
d, r, c = m.d, m.r, m.ballot
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(m.PLANS[k] for k in ("training", "fields", "answers"))
MODS = tuple(
    dict.fromkeys(
        (
            *original.MODS,
            original,
            m,
            repeat,
            r,
            c,
            c.baseline,
            c.paired,
            m.tally,
            m.tally.grid,
            m.tally.original,
            r.task,
            r.r,
        )
    )
)
QUESTION = pa.schema(
    [
        *original.QUESTION,
        pa.field("view", TEXT),
        pa.field("cuts", pa.list_(INT, 16)),
        pa.field("openings", pa.list_(INT, 16)),
    ]
)
OUTPUT = pa.schema([*original.OUTPUT, pa.field("view", TEXT)])
MOVE = pa.schema(
    dict(id=TEXT, view=TEXT, role=TEXT, player=TEXT, marker=INT, physical=INT, answer=TEXT)
)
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
    if key not in ("fields", "answers"):
        raise ValueError("Unexpected archive input")
    source = Path("reports") / (m.PLANS[key] + ".json.gz")
    answers = key == "answers"
    return d.read(
        source,
        docs[key]["raw" if answers else "archive"],
        c.LIMIT if answers else m.tally.LIM,
        packed=True,
    )


def forms(docs):
    return dict(train=docs["plan"]["drafts"]["train"], test=docs["questions"]["drawings"])


def questions(docs, split, drawings):
    encoding = docs["encoding"]["encoding"]
    for view, i, cuts, openings in m.bindings(split):
        yield m.question(split, view, i, drawings[i], encoding, (cuts, openings))


def practice(docs):
    return r.task.load_rows(
        "train", docs["tasks"]["design"], docs["tasks"]["training"], forms(docs)["train"]
    )


def evaluations(docs):
    answer = docs["answers"]
    scores = c.paired.verify(
        answer["job"], repeat.groups(docs), c.PLAYERS, tape(docs, "answers"), answer["checks"]
    )
    yield "readouts", "test", bounded(m.readout(scores), OUTPUT)
    yield "moves", "test", bounded(m.moves(answer["choices"]), MOVE)


def tests(docs):
    raw = tape(docs, "fields")
    summary, results = m.tally.panel(raw, forms(docs)["test"])
    if d.stamp(raw) != docs["fields"]["payload"] or summary != docs["fields"]["summary"]:
        raise ValueError("Changed test measurements")
    control = m.scores.Result.unpack(raw[d.REFERENCE]["20fs"])
    return {d.REFERENCE: control, **results}


def games(split, drawings, records):
    return bounded((m.payoff(split, i, q, records) for i, q in enumerate(drawings)), original.GAME)


def counts(docs):
    return m.sizes()


def make():
    docs, _, settings = plans()
    _, gear, cuts = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", gear),
        ("cuts", "geometry", cuts),
        ("starts", "settings", g.table(m.prior.starts(), original.START)),
    ]
    for split, rows in forms(docs).items():
        out.append(("questions", split, bounded(questions(docs, split, rows), QUESTION)))
        data = practice(docs) if split == "train" else tests(docs)
        out.append(("games", split, games(split, rows, data)))
        if split == "test":
            out.append(
                (
                    "trials",
                    split,
                    bounded((m.prior.screen(w, data[w]) for w in sorted(data)), original.TRIAL),
                )
            )
    out.extend(evaluations(docs))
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
        CARD, "AtomPile Cut Permutations", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
