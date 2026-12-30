"""Preserve untreated and prepared gears and all 88 independent repair screenings."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import gear_recovery as m
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import limit_rows as g
from . import patches
from . import signal_archive as base
from .body_archive import FLOAT, INT, TEXT, compressed, encoded

p, f, st, archive = g.p, g.f, g.st, g.p.archive
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/gear-recovery.md")
RECEIPT = Path("reports/gear-recovery-dataset.json")
PROOF = Path("reports/gear-recovery-audit.json")
TRADES = pa.schema(
    dict(
        move=INT,
        gear=TEXT,
        cut=pa.list_(INT),
        fill=pa.list_(INT),
        k_A2=pa.list_(FLOAT),
        submitted=pa.list_(TEXT),
        reversed=pa.list_(TEXT),
    )
)
RULES = ["opposed-loads", "load-paths", "service-loads", "prepared-gears", "return-exchange"]
DOCS = [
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
]
RAW = ["service-loads", "prepared-gears", "return-exchange-screen", "return-exchange"]
MODS = (
    m,
    m.joined,
    m.pre,
    m.pre.prior,
    m.score,
    m.task,
    m.task.contest,
    m.task.game,
    m.task.choices,
    m.task.choices.a,
    m.task.choices.t,
    m.service,
    m.service.rt,
    m.service.arc,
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
    patches,
    base,
    earlier,
    p,
    archive,
    package,
    turn_live,
)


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


def documents(*, partial=False):
    for label, k in m.PLANS.items():
        if partial and label == "screen":
            continue
        path = sources()[k + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing plan or control results")
        yield dict(name=label, sha256=digest(path), content=path.read_bytes().decode())


def bodies(docs):
    driver, body = f.c.stock()
    mass = f.c.mass(driver.atoms)
    stock = {"S8": g.rotor("S8", driver, mass)}
    for name in sorted(docs["preparation"]["bodies"].values()):
        if name == "reference":
            built = f.fleet()[name].machine.follower
            spec = docs["opposed"]
        else:
            spec = docs["paths"]
            ids = spec["nominees"][name]["removed"]
            if f.c.stamp(ids) != name or (
                name == m.task.PARENT and ids != docs["drawing"]["deleted"]
            ):
                raise ValueError("Earlier carbon inventory changed")
            built = body.build(ids).part
        data = f.describe(f.Rig(name, f.parts.Mesh(driver, built)))
        if (
            data != spec["roster"][name]
            or docs["before"]["bodies"][name]["mass_mDa"] != data["mass_mDa"]
        ):
            raise ValueError("Changed non-repaired controls")
        stock[name] = g.rotor(name, built, data["mass_mDa"])
    plan = docs["drawing"]
    for option in m.proposals(docs):
        i, name = option["move"], option["gear"]
        changes = m.task.game.edit(plan["row"], i, plan["deleted"])
        part = body.build(changes).part
        if (
            f.c.stamp(changes) != name
            or name in stock
            or f.c.mass(part.atoms) + mass != m.task.MASS
            or list(patches.composition(part)) != plan["counts"]
        ):
            raise ValueError("Different atomic edit")
        stock[name] = g.rotor(name, part, m.task.MASS)
    return stock


def content(*, partial=False):
    settings = g.table(documents(partial=partial), g.PLANS)
    labels = settings.to_pylist()
    docs = {v["name"]: json.loads(v["content"]) for v in labels}
    pins = {v["name"]: v["sha256"] for v in labels}
    m.check_inputs(docs, pins)
    stock = bodies(docs)
    tables = [
        ("plans", "settings", settings),
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        ("trades", "screen", g.table(m.proposals(docs), TRADES)),
    ]
    return docs, pins, stock, tables


def trials(study, raw, stock):
    if study == "screen":
        offset = 0
        for k, row in sorted(raw.items()):
            saved = sum(v["record"] is not None for *_, v in m.sequence(study, row))
            yield dict(
                study=study,
                gear=k,
                level=m.score.LEVEL,
                drawing=stock[k]["drawing"],
                pair_mDa=stock[k]["pair_mDa"],
                first_state=offset,
                saved=saved,
                record_json=encoded(row),
            )
            offset += saved
        return
    for v in g.trials("service", raw, stock):
        yield {**v, "study": study}


def raw_data(key, expected):
    path = p.R / (key + ".json.gz")
    if path.is_symlink() or digest(path) != expected["raw"]:
        raise ValueError("Changed raw measurements")
    return compressed(path, 16_000_000)


def baseline(docs):
    raw = raw_data("service-loads", docs["before"])
    names = docs["preparation"]["bodies"].values()
    return {level: {k: v[k] for k in names} for level, v in raw.items()}


def measurements(docs, pins, stock):
    reports = dict(
        untreated=docs["before"],
        prepared=p.report("prepared-gears"),
        screen=docs["screen"],
        repaired=p.report("return-exchange"),
    )
    if (
        reports["prepared"]["protocol"] != pins["preparation"]
        or reports["prepared"]["prior"] != pins["before"]
        or reports["repaired"]["screen"] != pins["screen"]
        or reports["repaired"]["players"] != pins["players"]
    ):
        raise ValueError("Wrong repair protocol")
    raw = {
        key: baseline(docs) if key == "untreated" else raw_data(file, reports[key])
        for key, file in zip(m.STUDIES, RAW, strict=True)
    }
    result = m.calculate(docs, pins, raw)
    tables = []
    for k in m.STUDIES:
        if any(reports[k][name] != v for name, v in result[k].items()):
            raise ValueError("Changed grade")
        tables.append(("trials", k, g.table(trials(k, raw[k], stock), g.TRIALS)))
        tables.append(("loads", k, g.table(m.loads(k, docs, raw[k], result[k]), g.LOADS)))
    return tables


def arrays(root, records, stock):
    for row in records.to_pylist():
        study = row["study"]
        gear = row["gear"]
        doc = json.loads(row["record_json"])
        folder = {
            "untreated": "service-loads",
            "prepared": "prepared-gears",
            "screen": "return-exchange/screen",
            "repaired": "return-exchange/final",
        }[study]
        for label, phase, _, _, item in m.sequence(study, doc):
            if item["record"] is None:
                continue
            basepath = g.reference({**row, "study": "service"}, doc, label)
            ref = Path(folder) / basepath.relative_to(
                Path("service-loads") / row["level"] if study == "screen" else "service-loads"
            )
            values = g.earlier.static(root, ref, stock[gear], item["record"])
            yield dict(gear=gear, level=row["level"], step=label, phase=phase, **values)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    docs, pins, stock, tables = content()
    for name, split, table in tables + measurements(docs, pins, stock):
        package.store(pkg, name, split, split, table)
        if name == "trials":
            base.partition(
                pkg, "states", split, arrays(root.resolve(strict=True), table, stock), g.STATES
            )
            print(split, pkg.totals["states"][split], flush=True)
    pkg.finish(
        CARD, "AtomPile Gear Recovery", "loads", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    db = m.evidence(dest, sha256=pin)
    if pkg.totals != db.counts:
        raise ValueError("Incomplete release")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed release inputs")
    db = m.evidence(folder, sha256=sha)
    docs, pins, stock, tables = content()
    for k, part, table in tables + measurements(docs, pins, stock):
        earlier.same(db, k, part, table)
    if m.plans(db) != (docs, pins) or st.inventory(db) != stock:
        raise ValueError("Mismatched plans or rotors")
    replay = m.grade(db)
    for k, file in zip(m.STUDIES, RAW, strict=True):
        expected = p.report(file)
        if any(expected[label] != v for label, v in replay[k].items()):
            raise ValueError("Different recovery result")
    n = sites = 0
    unique = set()
    for study in m.STUDIES:
        start = n
        for trial in m.trials(db, study):
            for point in m.points(db, trial, stock=stock):
                n += 1
                sites += len(point.data)
                unique.add(point.record["state_sha256"])
        if n - start != db.counts["states"][study]:
            raise ValueError("Changed state inventory")
        print(study, n - start, flush=True)
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        states=n,
        atom_records=sites,
        unique=len(unique),
        prepared=replay["prepared"]["passed"],
        selection=replay["screen"]["finalists"],
        full=replay["repaired"]["full"],
        primary=replay["repaired"]["primary"],
    )
