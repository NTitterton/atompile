"""Pack the original starts, repairs, paired scores and direct-contact measurements."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import preserve_repairs as m
from atompile import preserve_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import neighbor_archive as older
from . import path_archive as parent
from . import protected_checks as direct
from . import protected_trials as io
from .body_archive import INT, TEXT

prior, indexed, base, g, s = older.prior, older.indexed, older.base, older.g, older.s
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/preserve-repairs.md")
RECEIPT = Path("reports/preserve-repairs-dataset.json")
PROOF = Path("reports/preserve-repairs-audit.json")

RULES = ("five-loads", "protected-starts", "one-challenge", "keep-every-pass")
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = (
    "protected-training",
    "protected-initial",
    "protected-choices",
    "protected-alternatives",
    "protected-starts",
    "protected-steps",
    "protected-direct",
    "one-challenge-choices",
    "keep-every-pass",
    "motion-search",
    "launch-training",
)
MODS = tuple(
    dict.fromkeys(
        [
            m,
            repeat,
            m.network,
            m.network.panel,
            m.p,
            m.checks,
            m.grade,
            m.one,
            m.wording,
            m.launch,
            direct,
            io,
            parent,
            *parent.MODS,
        ]
    )
)
QUESTIONS = pa.schema(dict(id=TEXT, prompt=TEXT))
REQUEST = pa.schema([*prior.REQUEST, pa.field("explicit", TEXT)])
TRIAL = pa.schema(
    dict(
        id=INT,
        action=INT,
        word=TEXT,
        tooth=INT,
        cut=INT,
        **prior.MASK,
        wins=INT,
        recovered=INT,
        broken=INT,
        protected=INT,
        net=INT,
    )
)
CHOICE = pa.schema(dict(id=INT, player=TEXT, choice=INT, tooth=INT, cut=INT, word=TEXT))
PREDICTION = pa.schema(dict(id=INT, word=TEXT, player=TEXT, logits=pa.list_(pa.float32())))
TRAIN = pa.schema(
    dict(
        index=INT,
        fold=INT,
        draft=TEXT,
        masks=pa.list_(TEXT, m.g.G),
        neighbors=pa.list_(pa.int64(), m.g.ACTIONS),
        prior=pa.list_(pa.int64(), m.g.ACTIONS),
        teacher=pa.list_(INT, m.g.ACTIONS),
        reward=pa.list_(pa.list_(INT, 8), m.g.ACTIONS),
    )
)
TRANSITION = pa.schema(
    dict(
        index=INT,
        tooth=INT,
        source=INT,
        target=INT,
        count=INT,
        successes=INT,
        **{k: pa.list_(INT, m.s.N) for k in ("passes", "lost", "gains")},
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
    m.validate(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def train(h):
    words, masks = m.p.train_masks()
    _, payload = m.p.audit(h["learning"])
    data = m.p.Statistics.unpack(payload["estimates"])
    yield "training", "train", g.table(m.training_rows(words, masks, payload), TRAIN)
    yield "transitions", "fit", g.table(m.transitions(data), TRANSITION)


def starts(d, h):
    panel, _, initial = io.archive("initial", h["plan"], None, "check")
    if panel != d["plan"]:
        raise ValueError("Unexpected test plan")
    _, blocked = io.earlier.manifest()
    yield from parent.excluded(blocked)
    questions = (m.question(i, w, initial[i][0]) for i, w in enumerate(panel["drafts"]))
    messages = (m.request(i, w, initial[i][0]) for i, w in enumerate(panel["drafts"]))
    keys = (m.launches.key_data(i) for i in range(m.s.N))
    terms = m.previous.coefficients(d["development"]["weights"]["neighbors"])
    yield "questions", "test", g.table(questions, QUESTIONS)
    yield "requests", "test", g.table(messages, REQUEST)
    yield "starts", "settings", g.table(keys, prior.KEY)
    yield "interactions", "fit", g.table(terms, older.INTERACTION)


def decisions(d):
    for case in m.LABELS:
        yield "decisions", case, g.table(m.selections(case, d), CHOICE)
    for key, cases, path in (
        ("choices", m.network.CASES, m.network.TAPE),
        ("explicit", ["explicit"], m.wording.TAPE),
        ("fixed", ["fixed"], m.one.TAPE),
    ):
        if digest(path) != d[key]["logits"]:
            raise ValueError("Changed raw predictions")
        raw = s.raw(path, m.network.LIMIT)
        expected = {
            m.network.key(arm, j)
            for arm in (m.network.CASES if key == "choices" else ("observed",))
            for j in range(m.network.CHUNKS)
        }
        if set(raw) != expected:
            raise ValueError("Different score panels")
        for case in cases:
            rows = m.activation_rows(case, d["plan"]["drafts"], raw)
            yield "predictions", case, g.table(rows, PREDICTION)


def trials(d, h):
    specs = ("initial", "alternatives")

    def records(key):
        path = io.s.OUT[key]
        return io.s.rows(
            d["plan"], key, s.raw(io.s.OUT[key].with_name(path.name + ".gz"), io.s.LIMIT)
        )

    initial, rest = map(records, specs)
    result, raw = m.grade.grade(d["plan"], initial, rest, d["choices"])
    repeat.same(d["result"], result)
    if (
        digest(m.grade.TAPE) != d["result"]["archive"]
        or s.raw(m.grade.TAPE, m.grade.LIMIT) != raw
        or d["alternatives"]["proposals"] != h["choices"]
    ):
        raise ValueError("Different score details")
    for i, word in enumerate(d["plan"]["drafts"]):
        yield from m.trials(i, word, (*initial[i], *rest[i]))


def counts(d):
    return m.sizes(len(d["direct"]["drawings"]), d["fine"]["drawings"])


def make():
    d, h, settings = plans()
    out = [("plans", "settings", settings)]
    out.extend(train(h))
    out.extend(starts(d, h))
    out.extend(decisions(d))
    out.append(("trials", "test", g.table(trials(d, h), TRIAL)))
    _, exact = direct.archive_fields("check", None, h["result"], None)
    direct.archive_forces("check", None, h["result"], None, h["fine"])
    out.append(
        ("refinements", "proposed", g.table(m.earlier.refinement_rows(exact), parent.REFINEMENT))
    )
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
        CARD, "AtomPile Preserve Repairs", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
