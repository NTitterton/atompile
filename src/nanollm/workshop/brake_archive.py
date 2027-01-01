"""Build Five Brakes from the published motion receipts. Store no fitted weights."""

from __future__ import annotations

import json
from itertools import islice
from pathlib import Path

import pyarrow as pa

from atompile import brake_replay as repeat
from atompile import five_brakes as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import inspection_archive as prior
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/five-brakes.md")
RECEIPT = Path("reports/five-brakes-dataset.json")
PROOF = Path("reports/five-brakes-audit.json")

base, indexed, g = prior.base, prior.indexed, prior.g
d, p, c = m.d, m.p, repeat.decide
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(
    m.PLANS[k]
    for k in ("history", "original", "train", "votes", "test", "repeat", "fine", "direct")
)
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            d,
            p,
            m.prompt,
            m.scores,
            c,
            repeat.grade,
            repeat.physical,
            repeat.transfer,
            repeat.task,
            repeat.loads,
            repeat.loads.g,
            m.tooth_recipe,
            m.joined,
            prior,
            indexed,
            g,
            base,
            package,
        )
    )
)
QUESTION = pa.schema(
    dict(
        id=TEXT,
        drawing=TEXT,
        x=INT,
        y=INT,
        designer=TEXT,
        inspector=TEXT,
        prompt=TEXT,
        markers=pa.list_(TEXT, 16),
    )
)
GAME = pa.schema(
    dict(id=TEXT, drawing=TEXT, openings=pa.list_(pa.list_(LONG, 16), 16), robust=pa.list_(INT, 16))
)
START = pa.schema(dict(start=INT, opening=INT, drive=TEXT, condition=TEXT))
TRIAL_FIELDS = dict(
    drawing=TEXT,
    pass_masks=pa.list_(TEXT, 5),
    starts=pa.list_(INT),
    sums_micro_eV=pa.list_(pa.list_(LONG, 3)),
    trace=TEXT,
    openings=pa.list_(LONG, 16),
    robust=INT,
    credit=LONG,
)
TRIAL = pa.schema(TRIAL_FIELDS)
REFINEMENT = pa.schema(dict(step=TEXT, **TRIAL_FIELDS))
OUTPUT = pa.schema(dict(id=TEXT, player=TEXT, logits=pa.list_(pa.float32(), 32)))
MOVE = pa.schema(
    dict(
        id=TEXT, role=TEXT, player=TEXT, marker=INT, answer=TEXT, probabilities=pa.list_(pa.int64())
    )
)
LAUNCH = pa.schema(
    dict(
        drawing=TEXT,
        step_fs=FLOAT,
        brake_pN_nm=FLOAT,
        start=INT,
        opening=INT,
        drive=TEXT,
        condition=TEXT,
        status=TEXT,
        passed=BOOL,
        supply_eV=FLOAT,
        work_eV=FLOAT,
        uniform_eV=FLOAT,
        torque_pN_nm=FLOAT,
        record=TEXT,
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
    repeat.require(docs, pins)
    return docs, pins, g.table(items, g.PLANS)


def tape(docs, key, limit):
    name = m.PLANS[key]
    if name not in RAW:
        raise ValueError("Unknown measurement payload")
    return d.read(Path("reports") / (name + ".json.gz"), docs[key]["archive"], limit, packed=True)


def bounded(rows, schema):
    """Limit Python objects held for the largest energy and readout tables."""
    source = iter(rows)
    batches = []
    while chunk := list(islice(source, 256)):
        batches.append(pa.RecordBatch.from_pylist(chunk, schema=schema))
    return pa.Table.from_batches(batches, schema=schema)


def starts(docs):
    old = tape(docs, "history", 80_000_000)
    observed = tape(docs, "original", 46_000_000)
    saved = {}
    for group, nominal in ((old, True), (observed, False)):
        for item in group:
            if item["key"][2] != d.REFERENCE:
                continue
            key = tuple(item["key"]) + ((2,) if nominal else ())
            if key in saved:
                raise ValueError("Repeated reference start")
            saved[key] = dict(key=list(key), records=item["records"])
    order = repeat.reference_keys()
    if set(order) != set(saved):
        raise ValueError("Missing reference measurements")
    return [saved[k] for k in order]


def launches(docs, lab, control):
    if control:
        rows = starts(docs)
        drawings = {d.REFERENCE: docs["original"]["drawings"][d.REFERENCE]}
    else:
        rows = tape(docs, "direct", repeat.physical.LIMIT)
        drawings = docs["direct"]["drawings"]
    for name, part in drawings.items():
        repeat.geometry(lab, part, name)
    for group in rows:
        yield from repeat.launches(group, drawings[group["key"][2]], docs["service"])


def tables(docs, h, split, archive):
    drafts = docs["plan"]["drafts"][split]
    rows = repeat.task.load_rows(
        split, h["plan"], h[split], drafts, None if split == "train" else h["votes"]
    )
    prompts = (m.question(split, i, w, docs["encoding"]["encoding"]) for i, w in enumerate(drafts))
    yield "questions", split, bounded(prompts, QUESTION)
    yield "games", split, bounded((m.payoff(split, i, w, rows) for i, w in enumerate(drafts)), GAME)
    yield "trials", split, bounded((m.screen(w, r) for w, r in rows.items()), TRIAL)
    outputs = c.unpack(archive, split)
    yield "readouts", split, bounded(m.readout(split, outputs), OUTPUT)
    if split != "train":
        yield "moves", split, bounded(m.moves(docs["votes"], split), MOVE)


def refined(docs):
    data = tape(docs, "fine", d.LIMIT)
    layout = docs["selection"]
    if set(data) != set(layout["measure"]):
        raise ValueError("Wrong shortlisted designs")
    for w in layout["measure"]:
        if set(data[w]) != set(repeat.steps):
            raise ValueError("Wrong step sizes")
        for k in repeat.steps:
            row = m.scores.Result.unpack(data[w][k])
            yield dict(step=k, **m.screen(w, row))


def counts(docs):
    return m.sizes(len(docs["selection"]["measure"]), len(docs["direct"]["names"]))


def make():
    docs, h, settings = plans()
    lab, parts, cut = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
        ("starts", "settings", g.table(m.starts(), START)),
    ]
    raw = tape(docs, "votes", c.LIMIT)
    for split in d.PANELS:
        out.extend(tables(docs, h, split, raw))
    out.append(("refinements", "search", g.table(refined(docs), REFINEMENT)))
    for k in ("reference", "final"):
        out.append(("launches", k, bounded(launches(docs, lab, k == "reference"), LAUNCH)))
    limit = counts(docs)
    if (
        len(out) != sum(map(len, limit.values()))
        or len({(k, s) for k, s, _ in out}) != len(out)
        or any(len(t) != limit[k][s] for k, s, t in out)
    ):
        raise ValueError("Changed study sizes")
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
        CARD, "AtomPile Five Brakes", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
