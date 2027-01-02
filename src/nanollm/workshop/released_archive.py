"""Build Released Shapes and compare every state with the source ledgers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import released_shapes as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import held_shapes_archive as earlier
from . import released_rims as study
from .body_archive import FLOAT, INT, TEXT, VECTOR

c, h, r, d = m.c, m.h, m.r, m.d
NAME = m.NAME
OLD = earlier.old
base = earlier.base
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/released-shapes.md")
PROOF = Path("reports/released-shapes-audit.json")
RECEIPT = Path("reports/released-shapes-dataset.json")
PARENT = Path("reports/held-shapes-dataset.json")
PARTS = (
    m,
    r,
    c,
    h,
    h.mesh,
    h.gear_states,
    c.ms,
    study,
    study.controls,
    study.free,
    study.solve,
    study.pair,
    study.controls.stationary,
    earlier,
    OLD,
    OLD.rim_archive,
    base,
    turn_live,
    package,
)
TRIALS = pa.schema(
    dict(
        key=TEXT,
        drawing=TEXT,
        index=INT,
        load_pN_nm=INT,
        status=TEXT,
        stop=TEXT,
        loaded_sha256=TEXT,
        start_sha256=TEXT,
        isolated_sha256=TEXT,
        release_sha256=TEXT,
        maximum_A=FLOAT,
        rms_A=FLOAT,
        site=INT,
        delta_eV=FLOAT,
        above_tolerance=INT,
        result_json=TEXT,
    )
)
PAIRS = pa.schema(
    dict(
        key=TEXT,
        drawing=TEXT,
        status=TEXT,
        source_key=TEXT,
        state_sha256=TEXT,
        manifest=TEXT,
        count=INT,
        site_i=pa.list_(INT),
        site_j=pa.list_(INT),
        distance_A=pa.list_(FLOAT),
    )
)
STARTS = pa.schema(dict(key=TEXT, start_sha256=TEXT, loaded_sha256=TEXT, positions_angstrom=VECTOR))
STATES = pa.schema([*OLD.STATES, pa.field("energy_eV", FLOAT), pa.field("solver_json", TEXT)])


def sources():
    reports = (
        c.REPORT,
        r.REPORT,
        h.q.PLAN,
        h.q.REPORT,
        PARENT,
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    return {**{"rules-" + p.name: p for p in (c.CFG, r.CFG)}, **{p.name: p for p in reports}}


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(p) for k, p in sources().items()},
        raw={p.name: digest(p) for p in (c.RAW, r.RAW)},
        scripts={module.__name__: digest(Path(module.__file__)) for module in PARTS},
    )


def state(key, panel, item):
    values = np.asarray(item["atoms"], dtype="<f8")
    data = h.gear_states.array(len(values), values.tobytes(), item["state_sha256"])
    return dict(
        key=key,
        panel=panel,
        state_sha256=item["state_sha256"],
        energy_eV=item["energy_eV"],
        solver_json=d.encode({k: v for k, v in item.items() if k != "atoms"}).decode(),
        positions_angstrom=data[:, :3].tolist(),
        forces_eV_A=data[:, 3:].tolist(),
    )


def readouts():
    cfg = r.protocol()
    parent = c.protocol()
    pins = cfg["sources"]
    previous = d.read(c.REPORT, pins[str(c.REPORT)])
    results = d.read(r.REPORT, digest(r.REPORT))
    fixed = d.read(c.RAW, previous["archive_sha256"], c.LIMIT, packed=True)
    endpoints = d.read(r.RAW, results["archive_sha256"], r.SIZE, packed=True)
    if (
        base.read(PARENT)["sha256"] != m.PRIOR
        or parent["held_shapes"] != m.PRIOR
        or digest(h.q.REPORT) != parent["report"]
        or digest(h.q.PLAN) != base.read(h.q.REPORT)["inputs"]["plan"]
        or d.stamp(fixed) != previous["payload_sha256"]
        or d.stamp(fixed["poses"]) != previous["pose_sha256"]
        or d.stamp(endpoints) != results["payload"]
        or results["protocol"] != r.PIN
        or results["start_sha256"] != study.PINS
        or previous["protocol"] != c.PIN
    ):
        raise ValueError("Different earlier report, release or original state")
    return previous, results, fixed, endpoints


def tables(previous, results, fixed, endpoints):
    isolated = [state(k, "isolated", v["control"]) for k, v in sorted(fixed["controls"].items())]
    released = [
        state(k, "released", v["result"])
        for k, v in sorted(endpoints.items())
        if v["result"] is not None
    ]
    archive = [
        ("rotors", "geometry", earlier.rotors(base.read(h.q.PLAN))),
        (
            "trials",
            "release",
            pa.Table.from_pylist(
                [m.describe(v) for _, v in sorted(results["results"].items())], schema=TRIALS
            ),
        ),
        (
            "pairs",
            "signed",
            pa.Table.from_pylist([m.close_pairs(v) for v in fixed["poses"]], schema=PAIRS),
        ),
        ("states", "isolated", pa.Table.from_pylist(isolated, schema=STATES)),
        ("states", "released", pa.Table.from_pylist(released, schema=STATES)),
    ]
    signature = m.signatures(
        d.stamp({v["key"]: v["state_sha256"] for v in isolated}), previous, results
    )
    if signature["released"] != len(released):
        raise ValueError("Incomplete released states")
    return signature, archive


def prepared(held, prior, results, endpoints):
    cfg = r.protocol()
    selected = r.schedule(
        h.evidence(held, sha256=m.PRIOR), h.mesh.evidence(prior, sha256=h.PRIOR), cfg
    )
    replay = study.checked(selected, cfg, endpoints)
    if any(d.encode(results[k]) != d.encode(v) for k, v in replay.items()):
        raise ValueError("Changed alignment, positions, force checks or verdicts")
    entries = [
        dict(
            key=k,
            start_sha256=identity["start_sha256"],
            loaded_sha256=identity["initial"],
            positions_angstrom=x.tolist(),
        )
        for k, (identity, body, x, *_) in sorted(selected.items())
    ]
    return pa.Table.from_pylist(entries, schema=STARTS)


def prepare(dest, held, prior):
    docs = readouts()
    expected, items = tables(*docs)
    loaded = prepared(held, prior, docs[1], docs[3])
    pkg = Package(dest, link_large=True)
    for name, source in sources().items():
        pkg.add(source, "provenance/" + name)
    for title, part, table in [*items, ("starts", "loaded", loaded)]:
        package.store(pkg, title, part, part, table)
    sizes = m.counts(expected["released"])
    if pkg.totals != sizes:
        raise ValueError("Unexpected row counts")
    pkg.finish(
        CARD, "AtomPile Released Shapes", "trials", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    if d.encode(m.replay(m.evidence(dest, sha256=sha))) != d.encode(expected):
        raise ValueError("Different releases after round trip")
    return dict(**integrity.verify(dest, sha256=sha), counts=sizes, card=digest(CARD), **details())


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(src) for k, src in sources().items()):
            raise ValueError("Different measured sources")
    db = m.evidence(folder, sha256=sha)
    expected, groups = tables(*readouts())
    for title, part, block in groups:
        OLD.rim_archive.same(db, title, part, block)
    stats = m.replay(db)
    if d.encode(stats) != d.encode(expected):
        raise ValueError("Different inferred release outcomes")
    return dict(dataset=sha, counts=db.counts, **details(), **stats)
