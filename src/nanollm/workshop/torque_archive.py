"""Produce and audit the portable Torque Levels edition of AtomPile."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import torque_levels as m
from atompile import torque_replay as repeat
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import cut_archive as reference
from . import indexed_archive as indexed
from . import limit_rows as g
from .body_archive import BOOL, FLOAT, INT, TEXT

b, t = m.b, m.t
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/torque-levels.md")
RECEIPT = Path("reports/torque-levels-dataset.json")
PROOF = Path("reports/torque-levels-audit.json")
RULES = tuple(v[6:] for v in m.PLANS.values() if v.startswith("rules-"))
DOCS = tuple(v for v in m.PLANS.values() if not v.startswith("rules-"))
RAW = ("four-cuts", "load-steps", "released-shape", "second-rest", "tested-torque")
MODS = tuple(
    dict.fromkeys(
        (
            m,
            repeat,
            t,
            t.steps,
            m.rest,
            m.rest.shape,
            m.rest.gear_states,
            b,
            m.prompts,
            reference,
            *reference.MODS,
        )
    )
)
ORIGIN = dict(arm=TEXT, gear=TEXT, state_sha256=TEXT)
START = pa.schema(dict(**ORIGIN, energy_eV=FLOAT, record_json=TEXT))
XYZ = pa.list_(pa.list_(FLOAT, 3), m.N)
STATE = pa.schema(dict(**ORIGIN, positions_angstrom=XYZ, forces_eV_A=XYZ))
PANEL = dict(arm=TEXT, gear=TEXT, peak_pN_nm=INT)
PATH = pa.schema(dict(**PANEL, sign=TEXT, start_sha256=TEXT, path_json=TEXT))
CASE = dict(**PANEL, known=BOOL, bid_case=BOOL)
LOAD = pa.schema(
    dict(
        **CASE,
        sign=TEXT,
        signed_pN_nm=INT,
        last_load_pN_nm=INT,
        status=TEXT,
        first_mdeg=FLOAT,
        along_mdeg=FLOAT,
        release=TEXT,
        max_A=FLOAT,
        change_eV=FLOAT,
        returns=BOOL,
        passed=BOOL,
        reasons=pa.list_(TEXT),
        saved_sha256=pa.list_(TEXT),
    )
)
LEVEL = pa.schema(
    dict(
        **CASE,
        passes=INT,
        loaded=INT,
        returned=INT,
        minimum_mdeg=FLOAT,
        maximum_mdeg=FLOAT,
        misses=pa.list_(TEXT),
        passed=BOOL,
    )
)
INPUT = pa.schema(dict(id=INT, gear=TEXT, arm=TEXT, **reference.FEATURES))
CONTEXT = pa.schema(dict(id=INT, shift=INT, prompt=TEXT))
BID = pa.schema(
    dict(
        player=TEXT,
        arm=TEXT,
        gear=TEXT,
        offer_pN_nm=INT,
        credit_pN_nm=INT,
        abstained=BOOL,
        failed=BOOL,
    )
)
table = reference.table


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


def records(d, k, src, limit):
    path = Path("reports") / (src + ".json.gz")
    if not path.is_file() or path.is_symlink() or digest(path) != d[k]["raw"]:
        raise ValueError("Different force archive")
    return base.compressed(path, limit)


def originals(d):
    cfg = d["test"]
    direct = records(d, "four", "four-cuts", 4_000_000)
    old = records(d, "steps", "load-steps", 8_000_000)
    source = records(d, "released", "released-shape", 11_000_000)
    keys = m.rest.shape.expected(d["shape"], old)
    part, states = m.rest.shape.decode(source, d["shape"], keys)
    frames = {k: states[label] for k, label in d["rest"]["from"].items()}
    earlier = records(d, "second", "second-rest", 36_000_000)
    known = {}
    for a in ("shared", "original"):
        k = cfg["arms"][a]
        row = old[k + "-half"]
        if row["zero"]["record"] != direct[k]["zero"]["record"]:
            raise ValueError("Different original equilibrium")
        known[a] = row["directions"]
    known["shifted"] = {s: earlier["B-" + s]["trial"] for s in m.LABELS}
    zeros = {a: direct[k]["zero"] for a, k in cfg["arms"].items()}
    zeros["shifted"] = known["original"]["26+"]["release"]
    history = {
        a + "-1070": dict(
            arm=a,
            peak=b.HISTORY,
            protocol=t.PIN,
            wheel=cfg["arms"][a],
            start=zeros[a]["record"]["state_sha256"],
            directions=known[a],
        )
        for a in t.KNOWN
    }
    if part.signature() != d["four"]["drawings"][d["rest"]["wheel"]]["follower"]:
        raise ValueError("Different released follower")
    return zeros, frames, history


def tables(d, h, raw):
    lab, parts, recipe = reference.stock(d)
    cfg = d["test"]
    zeros, frames, history = originals(d)
    blocks = d["choices"]["blocks"]
    cases, votes = repeat.predictions(d, h, blocks)
    scores = repeat.trials(d, lab, zeros, frames, history, raw)
    grades = repeat.grade(d, scores, votes)
    out = [
        ("rotors", "geometry", parts),
        ("cuts", "geometry", recipe),
        ("starts", "test", table(m.starts(cfg, zeros), START)),
        ("states", "history", table(m.states(d["rest"], frames), STATE)),
        ("paths", "history", table(m.paths(cfg, history, history=True), PATH)),
        ("paths", "test", table(m.paths(cfg, raw), PATH)),
        ("loads", "test", table(m.loads(cfg, scores), LOAD)),
        ("levels", "test", table(m.levels(cfg, scores), LEVEL)),
        ("training", "train", table(m.old.training(d["examples"]), reference.TRAIN)),
        ("inputs", "test", table(m.inputs(cases), INPUT)),
        ("contexts", "test", table(m.contexts(cases), CONTEXT)),
        ("readouts", "test", table(m.readouts(blocks), reference.READOUT)),
        ("bids", "test", table(m.bids(cfg, votes, grades), BID)),
    ]
    for split in m.SIZES["questions"]:
        out.append(("questions", split, table(m.questions(split, cases), reference.QUESTION)))
    for role in m.SIZES["decisions"]:
        out.append(("decisions", role, table(m.decisions(role, cases, votes), reference.DECISION)))
    return out


def make():
    d, h, settings = plans()
    raw = records(d, "forces", "tested-torque", 16_000_000)
    out = [("plans", "settings", settings), *tables(d, h, raw)]
    if len(out) != sum(map(len, m.SIZES.values())) or any(
        m.SIZES[name][part] != len(data) for name, part, data in out
    ):
        raise ValueError("Unexpected torque table sizes")
    return d, out, m.SIZES


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, tables, expected = make()
    for name, part, table in tables:
        package.store(pkg, name, part, part, table)
    if pkg.totals != expected:
        raise ValueError("Changed archive sizes")
    pkg.finish(
        CARD, "AtomPile Torque Levels", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
    d, tables, expected = make()
    for name, part, table in tables:
        indexed.earlier.same(db, name, part, table)
    if m.joined.documents(db, m.PLANS)[0] != d:
        raise ValueError("Changed original plans")
    return dict(dataset=sha, counts=expected, **details(), **m.replay(db))
