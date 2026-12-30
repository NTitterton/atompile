"""Export every chain offered to the two searches, then regrade twelve flexible gears."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import trimmed_gears as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import limit_rows as g
from . import signal_archive as base
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT, compressed

p, f, st, archive = g.p, g.f, g.st, g.p.archive
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/trimmed-gears.md")
RECEIPT = Path("reports/trimmed-gears-dataset.json")
PROOF = Path("reports/trimmed-gears-audit.json")
CUTS = pa.schema(
    dict(
        step=INT,
        before=TEXT,
        option=INT,
        chain=pa.list_(INT),
        status=TEXT,
        saving_mDa=LONG,
        caps=INT,
        k_A2=pa.list_(FLOAT),
        selected=BOOL,
    )
)
RAW = ("load-paths-search", "edge-trimming-search", "edge-trimming")
MODS = (
    m,
    m.joined,
    m.e,
    m.result,
    m.old.paths,
    m.old.op,
    m.old,
    m.old.signals,
    st,
    st.atoms,
    st.free_states,
    st.ss,
    g,
    f,
    f.c,
    g.earlier,
    base,
    earlier,
    p,
    archive,
    package,
    turn_live,
)


def sources():
    return {
        **{
            "rules-" + k + ".json": p.C / (k + ".json")
            for k in ("opposed-loads", "load-paths", "edge-trimming")
        },
        **{k + ".json": p.R / (k + ".json") for k in (*m.PLANS.values(), "edge-trimming")},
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


def documents():
    for label, k in m.PLANS.items():
        path = p.R / (k + ".json")
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing plan or control results")
        yield dict(name=label, sha256=digest(path), content=path.read_bytes().decode())


def candidates(steps):
    for step in steps:
        for i, child in enumerate(step["options"]):
            yield dict(
                step=step["step"],
                before=step["before"],
                option=i,
                chain=child["chain"],
                status=child["status"],
                saving_mDa=m.e.saved(child["chain"]),
                caps=child.get("caps"),
                k_A2=child.get("k_A2"),
                selected=step["pick"] == i,
            )


def bodies(docs):
    driver, body = f.c.stock()
    stock = {"S8": g.rotor("S8", driver, f.c.mass(driver.atoms))}
    trim = docs["trim"]
    earlier = {m.e.BASE, *(v["regular"] for v in trim["matched"].values())}
    for key in sorted(earlier | set(trim["roster"])):
        plan = docs["paths"] if key in earlier else trim
        proposal = plan["nominees"][key]
        ids = proposal["removed"]
        built = body.build(ids)
        data = f.describe(f.Rig(key, f.parts.Mesh(driver, built.part)))
        if (
            f.c.stamp(ids) != key
            or proposal["caps"] != len(built.caps)
            or data != plan["roster"][key]
            or data["mass_mDa"] != proposal["mass_mDa"]
        ):
            raise ValueError("Changed geometry or pair mass")
        stock[key] = g.rotor(key, built.part, data["mass_mDa"])
    return stock


def content():
    settings = g.table(documents(), g.PLANS)
    docs = {r["name"]: json.loads(r["content"]) for r in settings.to_pylist()}
    m.result.validate(docs["trim"], docs["paths"])
    stock = bodies(docs)
    original = (o for o in g.proposals() if o["method"] == "free")
    tables = [
        ("plans", "settings", settings),
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        ("heritage", "free", g.table(original, g.PROPOSALS)),
    ]
    path = p.R / "edge-trimming-search.json.gz"
    if digest(path) != docs["trim"]["search"]:
        raise ValueError("Different search")
    runs = compressed(path, 8_000_000)
    if set(runs) != set(m.e.PLANS):
        raise ValueError("Changed policies")
    for k in m.e.PLANS:
        tables.append(("cuts", k, g.table(candidates(runs[k]), CUTS)))
    return docs, stock, tables


def measurements(docs, stock):
    path = p.R / "edge-trimming.json.gz"
    report = p.report("edge-trimming")
    if digest(path) != report["raw"] or report["plan"] != digest(p.R / "edge-trimming-plan.json"):
        raise ValueError("Wrong test records")
    raw = compressed(path, 16_000_000)
    op = docs["opposed"]
    result = m.result.grade(
        docs["trim"], docs["paths"], docs["prior"], raw, op["fields"], op["limits"]
    )
    if any(report[k] != v for k, v in result.items()):
        raise ValueError("Changed winner or control")
    trials = g.table(({**t, "study": "followup"} for t in g.trials("paths", raw, stock)), g.TRIALS)
    loads = g.table(m.old.load_rows("paths", docs, raw, result["all_drawings"]), g.LOADS)
    return trials, loads


def arrays(root, trials, stock):
    for trial in trials.to_pylist():
        gear = trial["gear"]
        for label, phase, _, _, item in st.sequence("paths", json.loads(trial["record_json"])):
            if item["record"] is None:
                continue
            ref = Path("edge-trimming") / "first" / gear / (label + ".bin")
            values = g.earlier.static(root, ref, stock[gear], item["record"])
            yield dict(gear=gear, level=None, step=label, phase=phase, **values)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    docs, stock, tables = content()
    trials, loads = measurements(docs, stock)
    for name, split, table in [
        *tables,
        ("trials", "followup", trials),
        ("loads", "followup", loads),
    ]:
        package.store(pkg, name, split, split, table)
    base.partition(
        pkg, "states", "followup", arrays(root.resolve(strict=True), trials, stock), g.STATES
    )
    pkg.finish(
        CARD, "AtomPile Trimmed Gears", "loads", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    db = m.evidence(dest, sha256=pin)
    if pkg.totals != db.counts:
        raise ValueError("Incomplete trim archive")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed evidence")
    db = m.evidence(folder, sha256=sha)
    docs, stock, tables = content()
    trials, loads = measurements(docs, stock)
    for k, part, table in [*tables, ("trials", "followup", trials), ("loads", "followup", loads)]:
        earlier.same(db, k, part, table)
    if docs != m.plans(db)[0] or stock != st.inventory(db):
        raise ValueError("Wrong plans or drawings")
    selection = m.selection(db)
    for policy in m.e.PLANS:
        walk = list(m.bodies(db, policy))
        if len(walk) != 1 + selection["paths"][policy]["removed_chains"]:
            raise ValueError("Changed path length")
    replay = m.grade(db)
    expected = p.report("edge-trimming")
    if any(expected[k] != v for k, v in replay.items()):
        raise ValueError("Different replay")
    n = sites = 0
    ids = set()
    for trial in m.trials(db):
        for point in m.points(db, trial, stock=stock):
            n += 1
            sites += len(point.data)
            ids.add(point.record["state_sha256"])
    if n != db.counts["states"]["followup"]:
        raise ValueError("Missing state")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        states=n,
        atom_records=sites,
        unique=len(ids),
        paths=selection["paths"],
        trimmed=replay["trimmed"],
    )
