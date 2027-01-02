"""Build the Fine Brakes archive and compare it with a local or published copy."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import fine_brake_replay as repeat
from atompile import fine_brakes as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import brake_archive as original
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT

NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/fine-brakes.md")
RECEIPT = Path("reports/fine-brakes-dataset.json")
PROOF = Path("reports/fine-brakes-audit.json")
base, indexed, g, prior = original.base, original.indexed, original.g, original.prior
d = m.d
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = tuple(
    m.PLANS[k]
    for k in (
        "history",
        "original",
        "test",
        "repeat",
        "fine",
        "direct",
        "random",
        "survey",
        "finals",
    )
)
MODS = tuple(
    dict.fromkeys(
        (
            *original.MODS,
            original,
            m,
            repeat,
            repeat.motors,
            m.comparison,
            m.survey,
            repeat.contact,
            repeat.contact.verify,
        )
    )
)
SCENE = pa.struct({k: v for k, v in original.TRIAL_FIELDS.items() if k != "drawing"})
PAIR = pa.schema(
    dict(
        drawing=TEXT,
        screen=SCENE,
        short=SCENE,
        fine=SCENE,
        joint=pa.struct(dict(robust=INT, credit=LONG, score=FLOAT, mask=TEXT)),
        gained=INT,
        lost=INT,
    )
)
MOVE = pa.schema(
    dict(
        index=INT,
        draft=TEXT,
        player=TEXT,
        cuts=TEXT,
        drawing=TEXT,
        passes=pa.list_(INT, 4),
        credit=pa.list_(LONG, 4),
    )
)
# The shared-start sums can exceed 20 billion microelectronvolts.
WORK = pa.list_(pa.list_(pa.int64(), 2), 2)
RANK = pa.schema(
    dict(
        drawing=TEXT,
        edits=INT,
        entry=TEXT,
        coarse_rank=INT,
        joint_rank=INT,
        passes=pa.list_(INT, 4),
        joint_credit=LONG,
        shared=INT,
        vs_uniform_gained=INT,
        vs_uniform_lost=INT,
        qualified=BOOL,
        reference_micro_eV=WORK,
        candidate_micro_eV=WORK,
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


def raw_pairs(docs):
    selected = tape(docs, "random", 12_000_000)
    early = tape(docs, "fine", d.LIMIT)
    later = tape(docs, "survey", m.survey.LIMIT)
    ref = d.REFERENCE
    if (
        set(early) & set(later) != {ref}
        or set(early) != set(docs["roster"]["known"])
        or set(later) != set(docs["roster"]["measure"])
        or selected[ref] != early[ref]
        or early[ref] != later[ref]
    ):
        raise ValueError("Changed overlap or control")
    del selected[ref]
    return {"test": selected, "repeat": early | later}


def fields(docs):
    out = [("starts", "settings", g.table(m.game.starts(), original.START))]
    refinements = raw_pairs(docs)
    for split, fine in refinements.items():
        packed = tape(docs, split, 36_000_000)
        coarse = dict(packed)
        if (
            len(packed) != len(coarse)
            or len(coarse) != d.DRAWINGS[split]
            or len(fine) != m.COUNTS[split]
            or not set(fine) <= set(coarse)
            or any(set(v) != set(m.GRID[1:]) for v in fine.values())
        ):
            raise ValueError("Changed population or field keys")
        pairs = {}
        for w in sorted(fine):
            steps = [coarse[w], *(fine[w][k] for k in m.GRID[1:])]
            pairs[w] = m.Pair(w, *(m.score.Result.unpack(r) for r in steps))
        out.append(("pairs", split, original.bounded((q.row() for q in pairs.values()), PAIR)))
        if split == "test":
            out.append(("moves", split, original.bounded(m.moves(docs["answers"], pairs), MOVE)))
    report = docs["survey"]
    labels = report["prior"] | report["nominations"]
    items = m.rankings(docs["roster"]["order"], report["tables"], labels)
    out.append(("ranking", "repeat", original.bounded(items, RANK)))
    return out


def extra(docs, lab):
    rows = tape(docs, "finals", repeat.contact.LIMIT)
    drawings = docs["finals"]["drawings"]
    for w, a in drawings.items():
        repeat.original.geometry(lab, a, w)
    for group in rows:
        yield from repeat.original.launches(group, drawings[group["key"][2]], docs["service"])


def make():
    docs, _, settings = plans()
    lab, parts, cut = prior.stock()
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", parts),
        ("cuts", "geometry", cut),
    ]
    out.extend(fields(docs))
    for split, control in (("reference", True), ("final", False)):
        out.append(
            (
                "launches",
                split,
                original.bounded(original.launches(docs, lab, control), original.LAUNCH),
            )
        )
    out.append(("launches", "survey", original.bounded(extra(docs, lab), original.LAUNCH)))
    if {(k, s): len(table) for k, s, table in out} != {
        (k, s): v for k, p in m.sizes().items() for s, v in p.items()
    }:
        raise ValueError("Wrong field or contact counts")
    return docs, out


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    expected = m.sizes()
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(CARD, "AtomPile Fine Brakes", "pairs", {k: turn_live.CAD[k] for k in ("S8", "H16")})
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
    return dict(dataset=sha, counts=m.sizes(), **details(), **m.replay(db))
