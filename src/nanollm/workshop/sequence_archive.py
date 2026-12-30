"""Preserve consecutive push and release states together with their independent controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import repeated_loads as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import limit_rows as g
from . import recovery_archive as original
from . import signal_archive as base
from .body_archive import BOOL, FLOAT, INT, TEXT, encoded

p, f, st, archive = g.p, g.f, g.st, g.p.archive
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/repeated-loads.md")
RECEIPT = Path("reports/repeated-loads-dataset.json")
PROOF = Path("reports/repeated-loads-audit.json")
REFERENCE = pa.schema(dict(source=TEXT, record_json=TEXT))
CYCLE = pa.schema(
    dict(
        role=TEXT,
        gear=TEXT,
        index=INT,
        level=TEXT,
        axis=TEXT,
        torque_pN_nm=INT,
        attempted=BOOL,
        resolved=BOOL,
        returned=BOOL,
        local=BOOL,
        within=BOOL,
        passed=BOOL,
        independent=BOOL,
        actual_pN_nm=FLOAT,
        deflection_mdeg=FLOAT,
        return_A=FLOAT,
        drift_A=FLOAT,
        energy_change_eV=FLOAT,
    )
)
LOADS = pa.schema(
    [
        pa.field("move", INT),
        pa.field("start", TEXT),
        pa.field("under", TEXT),
        pa.field("after", TEXT),
        *g.LOADS,
    ]
)
RULES = (
    "prepared-gears",
    "load-sequences",
    "rim-patch",
    "steady-patch",
)
DOCS = (
    "opposed-loads-plan",
    "load-paths-plan",
    "service-loads-plan",
    "service-loads",
    "return-exchange-plan",
    "exchange-choices",
    "return-exchange-choices",
    "return-exchange-screen",
    "prepared-gears",
    "return-exchange",
    "load-sequences",
    "rim-patch-plan",
    "rim-patch",
    "steady-patch",
)
RAW = (
    "service-loads",
    "prepared-gears",
    "return-exchange-screen",
    "return-exchange",
    "load-sequences",
    "steady-patch",
)
MODS = (m, m.seq, m.patch, m.patch.patch, original, *original.MODS)


def sources():
    return {
        **{"rules-" + k + ".json": p.C / (k + ".json") for k in RULES},
        **{k + ".json": p.R / (k + ".json") for k in DOCS},
        **{
            v.name: v
            for v in (
                Path("sources/catalog.json"),
                Path("sources/objects.csv"),
                Path("third_party/Diamond_Machine_Parts.LICENSE"),
            )
        },
    }


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={mod.__name__: digest(Path(mod.__file__)) for mod in MODS},
        raw={k + ".json.gz": digest(p.R / (k + ".json.gz")) for k in RAW},
    )


def plans(partial=False):
    files = sources()
    entries = []
    for name, title in m.PLANS.items():
        if partial and name in ("repair", "history_score", "observed"):
            continue
        path = files[title + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing comparison plan")
        entries.append(dict(name=name, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {x["name"]: json.loads(x["content"]) for x in entries}
    pins = {x["name"]: x["sha256"] for x in entries}
    m.check(docs, pins, partial=partial)
    return docs, pins, g.table(entries, g.PLANS)


def rotors(d):
    previous = original.bodies(d)
    names = {"S8", *d["history"]["gears"].values(), *m.moves(d)}
    if len(names) != 10:
        raise ValueError("Repeated gear")
    return {k: previous[k] for k in sorted(names)}


def runs(paths, mode, stock):
    offset = 0
    for role in m.ROLES:
        item = paths[role][mode]
        name = item["gear"]
        n = sum(v["record"] is not None for *_, v in m.sequence(item))
        yield dict(
            study=mode,
            level=role,
            gear=name,
            drawing=stock[name]["drawing"],
            pair_mDa=stock[name]["pair_mDa"],
            first_state=offset,
            saved=n,
            record_json=encoded(item),
        )
        offset += n


def arrays(root, table, stock):
    for rec in table.to_pylist():
        gear, level, mode = rec["gear"], rec["level"], rec["study"]
        doc = json.loads(rec["record_json"])
        if mode == "steady":
            for tag, phase, _, _, item in st.sequence("service", doc):
                if item["record"] is None:
                    continue
                ref = g.reference(dict(rec, study="service"), doc, tag)
                label = Path("steady-patch", *ref.parts[1:])
                fields = g.earlier.static(root, label, stock[gear], item["record"])
                yield dict(gear=gear, level=level, step=tag, phase=phase, **fields)
        elif mode in m.MODES:
            for folder, phase, stem, item in m.sequence(doc):
                if item["record"] is None:
                    continue
                label = Path("load-sequences", level, "measure", mode, folder, stem)
                fields = g.earlier.static(root, label, stock[gear], item["record"])
                yield dict(gear=gear, level=level, step=folder, phase=phase, **fields)
        else:
            raise ValueError("Unexpected measurement path")


def read(d):
    raw = {
        study: original.baseline(d) if study == "untreated" else original.raw_data(file, d[key])
        for study, key, file in zip(
            m.ACTIVE, ("before", "prepared", "screen", "repair"), RAW[:4], strict=True
        )
    }
    ledger = original.raw_data("load-sequences", d["history_score"])
    extra = original.raw_data("steady-patch", dict(raw=d["observed"]["records"]))
    if set(extra) != {"records", "parent", "patches"}:
        raise ValueError("Wrong patch archive")
    return raw, ledger, extra.pop("records"), extra


def tables(d, pins, settings, stock, raw, ledger, records, markers):
    rests = m.reset(d, pins, raw)
    report = m.history(d, ledger, rests)
    tests = m.exceptions(d, raw, records, markers)
    out = [
        ("plans", "settings", settings),
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        (
            "references",
            "previous",
            g.table((dict(source=k, record_json=encoded(raw[k])) for k in m.ACTIVE), REFERENCE),
        ),
        (
            "references",
            "markers",
            g.table([dict(source="steady", record_json=encoded(markers))], REFERENCE),
        ),
        ("trials", "steady", g.table(original.trials("steady", records, stock), g.TRIALS)),
        ("loads", "steady", g.table(m.loads_table(tests), LOADS)),
    ]
    for mode in m.MODES:
        out.append(("trials", mode, g.table(runs(ledger, mode, stock), g.TRIALS)))
        out.append(("cycles", mode, g.table(m.cycles_table(d, mode, report, rests), CYCLE)))
    if {k: {v: t.num_rows for label, v, t in out if k == label} for k in m.COUNTS} != m.COUNTS:
        raise ValueError("Incomplete observations")
    return out


def content():
    d, h, plan = plans()
    stock = rotors(d)
    raw, ledger, records, markers = read(d)
    output = tables(d, h, plan, stock, raw, ledger, records, markers)
    return d, stock, markers, output


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, stock, _, output = content()
    for name, split, table in output:
        package.store(pkg, name, split, split, table)
        if name == "trials":
            base.partition(
                pkg, "states", split, arrays(root.resolve(strict=True), table, stock), g.STATES
            )
    pkg.finish(
        CARD, "AtomPile Repeated Loads", "cycles", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    db = m.evidence(dest, sha256=pin)
    if pkg.totals != db.counts:
        raise ValueError("Missing history tables")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def audit(db, d, stock, markers):
    path_states = 0
    sites = 0
    seen = set()
    for mode in (*m.MODES, "steady"):
        count = 0
        for trial in m.trials(db, mode, d):
            k = trial["gear"]
            for point in m.points(db, trial, stock=stock, docs=d):
                count += 1
                sites += len(point.data)
                seen.add(point.record["state_sha256"])
                if mode == "steady":
                    value = markers["patches"][trial["level"]][k][point.name]
                    core = d["patch"]["links"][k]["core"]
                    if value["state"] != point.record["state_sha256"] or not np.array_equal(
                        point.data[core, :3], value["xyz"]
                    ):
                        raise ValueError("Changed patch positions")
        if count != db.counts["states"][mode]:
            raise ValueError("Incorrect state count")
        path_states += count
    return dict(states=path_states, atom_records=sites, unique=len(seen))


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed provenance")
    db = m.evidence(folder, sha256=sha)
    d, stock, markers, output = content()
    for name, split, table in output:
        earlier.same(db, name, split, table)
    if m.plans(db)[0] != d or m.inventory(db, d) != stock:
        raise ValueError("Unmatched material")
    visits, tests = m.replay(db)
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        **audit(db, d, stock, markers),
        tested=visits["requests"],
        passes={k: v["passes"] for k, v in visits["results"].items()},
        full=tests["full"],
        stable=tests["steady"],
    )
