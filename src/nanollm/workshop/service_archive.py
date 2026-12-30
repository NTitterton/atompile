"""Pack a service comparison with aligned static trials and drive measurements."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import gear_service as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as standard
from . import crossed_teeth as cuts
from . import elastic_archive as earlier
from . import limit_rows as g
from . import signal_archive as base
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT, compressed, encoded

f, st, archive = g.f, g.st, standard
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/gear-service.md")
RECEIPT = Path("reports/gear-service-dataset.json")
PROOF = Path("reports/gear-service-audit.json")
RULES = (
    "five-loads",
    "service-motion",
    "crossed-gears",
)
DOCS = (
    "crossed-gears-plan",
    "service-loads",
    "rim-limits-dataset",
    "tooth-patterns",
    "motion-proposals",
    "tooth-motion",
    "motion-trials",
    "service-motion",
    "crossed-motion",
    "crossed-loads",
    "crossed-gears",
    "load-paths-plan",
    "opposed-loads-plan",
)
RAW = (
    "tooth-motion",
    "motion-trials",
    "service-motion",
    "crossed-motion",
    "crossed-loads",
)
MODS = (
    m,
    m.scores,
    m.grid,
    m.grid.parents,
    m.grid.motion,
    m.grid.launches,
    m.grid.motion.g,
    m.grid.motion.g.brake,
    m.force,
    m.flight,
    m.flight.pilot,
    m.joined,
    st,
    st.a,
    st.a.signals,
    st.atoms,
    st.ss,
    st.free_states,
    g,
    g.earlier,
    f,
    f.c,
    cuts,
    cuts.m,
    cuts.s,
    standard,
    base,
    earlier,
    package,
    turn_live,
)
KEY = dict(
    gear=TEXT, code=INT, opening=INT, motor=TEXT, start=TEXT, tooth=INT, register=INT, clock=INT
)
LAUNCH = pa.schema(
    dict(
        **KEY,
        panel=TEXT,
        status=TEXT,
        passed=BOOL,
        motion_ok=BOOL,
        energy_limit=BOOL,
        failed=pa.list_(TEXT),
        mean_torque_pN_nm=FLOAT,
        supply_eV=FLOAT,
        steps=pa.int32(),
        result_json=TEXT,
    )
)
PAIR = pa.schema(dict(**KEY, first=BOOL, fine=BOOL, passed=BOOL, lower_pN_nm=FLOAT))
SCORES = pa.schema(
    dict(
        gear=TEXT,
        series=TEXT,
        sha256=TEXT,
        mass_mDa=LONG,
        drive=TEXT,
        static_passes=INT,
        starts=INT,
        passed=INT,
        qualifies=BOOL,
        floor_pN_nm=FLOAT,
        mean_with_zeros_pN_nm=FLOAT,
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


def plans(partial=False):
    files = sources()
    entries = []
    for k, title in m.PLANS.items():
        if partial and k in {"indexed", "parents", "crossed", "loads", "summary"}:
            continue
        path = files[title + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing comparison plan")
        entries.append(dict(name=k, sha256=digest(path), content=path.read_bytes().decode()))
    d = {v["name"]: json.loads(v["content"]) for v in entries}
    pins = {v["name"]: v["sha256"] for v in entries}
    m.check(d, pins)
    return d, pins, g.table(entries, g.PLANS)


def geometry(d):
    driver, body = f.c.stock()
    stock = {"S8": g.rotor("S8", driver, f.c.mass(driver.atoms))}
    fleet = f.fleet()
    parents = {}
    for name in m.PARENTS:
        key = d["parent"]["drawings"][name]["key"]
        if name in m.grid.parents.CONTROLS:
            model = fleet[key]
            original = d["opposed"]["roster"][key]
        else:
            ids = d["paths"]["nominees"][key]["removed"]
            if f.c.stamp(ids) != key:
                raise ValueError("Changed starting body")
            model = f.Rig(key, f.parts.Mesh(driver, body.build(ids).part))
            original = d["paths"]["roster"][key]
        desc = f.describe(model)
        if desc != original:
            raise ValueError("Changed original gear")
        parents[name] = desc
        stock[name] = g.rotor(name, model.machine.follower, desc["mass_mDa"])
    if "parents" in d and parents != d["parents"]["drawings"]:
        raise ValueError("Different grade assignment")
    words = m.grid.PROGRAMS
    controls = {
        "uniform": d["controls"]["drawings"][words["uniform"]]["drawing"],
        "indexed": d["prediction"]["drawings"][words["indexed"]],
    }
    drawings, meshes = cuts.cross(d["rules"], d["paths"], controls)
    if drawings != d["fixture"]["drawings"]:
        raise ValueError("Changed crossed gears")
    for name, pair in meshes.items():
        stock[name] = g.rotor(name, pair.follower, drawings[name]["mass_mDa"])
    return stock, parents


def read(k, receipt, entry="archive"):
    path = Path("reports") / (k + ".json.gz")
    if digest(path) != receipt[entry]:
        raise ValueError("Changed measurements")
    return compressed(path, 38_000_000)


def launch_records(d):
    records = {part: read(m.PLANS[part], d[part]) for part in ("parents", "crossed")}
    records["lower"] = m.low_groups({k: read(m.PLANS[k], d[k]) for k in m.grid.PROGRAMS})
    return records


def trials(raw, stock):
    offset = 0
    for name, x in sorted(raw.items()):
        rotor = stock[name]
        n = sum(q["record"] is not None for *_, q in st.sequence("service", x))
        yield dict(
            study="crossed",
            level="middle",
            gear=name,
            drawing=rotor["drawing"],
            pair_mDa=rotor["pair_mDa"],
            first_state=offset,
            saved=n,
            record_json=encoded(x),
        )
        offset += n


def arrays(root, items, stock):
    for trial in items.to_pylist():
        gear = trial["gear"]
        doc = json.loads(trial["record_json"])
        for label, phase, _, _, item in st.sequence("service", doc):
            if item["record"] is None:
                continue
            ref = g.reference(dict(trial, study="service"), doc, label)
            relative = Path("crossed-loads", *ref.parts[1:])
            values = g.earlier.static(root, relative, stock[gear], item["record"])
            yield dict(gear=gear, level="middle", step=label, phase=phase, **values)


def tables(d, pins, plans_table, stock, records, raw):
    panels = {k: m.matrix(d, k, records[k]) for k in m.GROUPS}
    grades = dict(parents=m.parents(d), crossed=m.static(d, pins, raw))
    m.grade(d, panels, grades)
    items = g.table(trials(raw, stock), g.TRIALS)
    out = [
        ("plans", "settings", plans_table),
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        ("trials", "crossed", items),
        ("scores", "middle", g.table(m.scores_table(d, panels, grades), SCORES)),
    ]
    for part in m.GROUPS:
        out.append(("launches", part, g.table(m.launches(records[part], panels[part]), LAUNCH)))
        out.append(("paired", part, g.table(m.decisions(panels[part]), PAIR)))
        if part in grades:
            out.append(("loads", part, g.table(m.signed(grades[part]), g.LOADS)))
    if {k: {q: r.num_rows for kt, q, r in out if kt == k} for k in m.COUNTS} != m.COUNTS:
        raise ValueError("Missing service tables")
    return items, out


def make():
    d, pins, settings = plans()
    stock, _ = geometry(d)
    raw = read("crossed-loads", d["loads"], "raw")
    records = launch_records(d)
    items, out = tables(d, pins, settings, stock, records, raw)
    return d, stock, items, out


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, stock, items, output = make()
    for name, part, table in output:
        package.store(pkg, name, part, part, table)
    base.partition(
        pkg, "states", "crossed", arrays(root.resolve(strict=True), items, stock), g.STATES
    )
    pkg.finish(
        CARD, "AtomPile Gear Service", "scores", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    db = m.evidence(dest, sha256=pin)
    if pkg.totals != db.counts:
        raise ValueError("Incomplete archive")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different provenance")
    db = m.evidence(folder, sha256=sha)
    d, stock, _, output = make()
    for key, part, table in output:
        earlier.same(db, key, part, table)
    if m.plans(db)[0] != d or m.inventory(db, d) != stock:
        raise ValueError("Different plans or moving pair")
    results = m.replay(db)
    n = atoms = 0
    for trial in m.trials(db):
        for q in m.points(db, trial, stock=stock):
            n += 1
            atoms += len(q.data)
    if n != db.counts["states"]["crossed"]:
        raise ValueError("Missing saved state")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        states=n,
        atom_records=atoms,
        rotor_atoms=sum(len(x["atomic_numbers"]) for x in stock.values()),
        launches=sum(db.counts["launches"].values()),
        primary=results["primary"],
        transfers=results["transfers"],
    )
