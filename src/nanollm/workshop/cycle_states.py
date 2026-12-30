"""Preserve complete load histories of the four screened eight-carbon repairs."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import repair_cycles as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import limit_rows as g
from . import recovery_archive as original
from . import sequence_archive as old
from . import signal_archive as base
from .body_archive import BOOL, FLOAT, TEXT, encoded

p, f, st, archive = g.p, g.f, g.st, g.p.archive
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/repair-cycles.md")
RECEIPT = Path("reports/repair-cycles-dataset.json")
PROOF = Path("reports/repair-cycles-audit.json")
TRIALS = pa.schema([*g.TRIALS, pa.field("patch_json", TEXT)])
CYCLE = pa.schema(
    [
        *old.CYCLE,
        pa.field("before", TEXT),
        pa.field("loaded", TEXT),
        pa.field("after", TEXT),
        pa.field("distance_from_A", FLOAT),
        pa.field("distance_from_B", FLOAT),
        pa.field("patch_pass", BOOL),
    ]
)
RULES = ("repair-sequences",)
DOCS = tuple(list(m.PLANS.values())[1:])
RAW = ("steady-patch", "repair-sequences")
MODS = (m, m.rule, old, *old.MODS)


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


def plans():
    files = sources()
    rows = []
    for name, title in m.PLANS.items():
        path = files[title + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing report or configuration")
        rows.append(dict(name=name, sha256=digest(path), content=path.read_bytes().decode()))
    docs = {x["name"]: json.loads(x["content"]) for x in rows}
    pins = {x["name"]: x["sha256"] for x in rows}
    m.validate(docs, pins)
    return docs, g.table(rows, g.PLANS)


def rotors(d):
    driver, body = f.c.stock()
    mass = f.c.mass(driver.atoms)
    roster = {"S8": g.rotor("S8", driver, mass)}
    plan = d["drawing"]
    for role in m.ROLES:
        name = d["rules"]["gears"][role]
        move = int(role.split("-")[1])
        changes = m.rule.anchor.task.game.edit(plan["row"], move, plan["deleted"])
        part = body.build(changes).part
        if (
            f.c.stamp(changes) != name
            or name in roster
            or f.c.mass(part.atoms) + mass != m.rule.anchor.task.MASS
        ):
            raise ValueError("Changed carbon inventory or mass")
        roster[name] = g.rotor(name, part, m.rule.anchor.task.MASS)
    return roster


def runs(paths, mode, stock):
    offset = 0
    for role in m.ROLES:
        item = paths[role][mode]
        trial = item["trial"]
        name = trial["gear"]
        n = sum(v["record"] is not None for *_, v in m.original.sequence(trial))
        yield dict(
            study=mode,
            level=role,
            gear=name,
            drawing=stock[name]["drawing"],
            pair_mDa=stock[name]["pair_mDa"],
            first_state=offset,
            saved=n,
            record_json=encoded(trial),
            patch_json=encoded(item["patches"]),
        )
        offset += n


def arrays(root, table, stock):
    for rec in table.to_pylist():
        gear, role, mode = rec["gear"], rec["level"], rec["study"]
        trial = json.loads(rec["record_json"])
        for folder, phase, stem, item in m.original.sequence(trial):
            if item["record"] is None:
                continue
            label = Path("repair-sequences", role, "measure", mode, folder, stem)
            fields = g.earlier.static(root, label, stock[gear], item["record"])
            yield dict(gear=gear, level=role, step=folder, phase=phase, **fields)


def content():
    d, plan = plans()
    stock = rotors(d)
    ledger = original.raw_data("repair-sequences", d["score"])
    baseline = original.raw_data("steady-patch", dict(raw=d["prior"]["records"]))
    report = m.score(d, baseline, ledger)
    previous = dict(source="steady-patch", record_json=encoded(baseline))
    out = [
        ("plans", "settings", plan),
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        ("references", "previous", g.table([previous], old.REFERENCE)),
    ]
    for mode in m.MODES:
        out.append(("trials", mode, g.table(runs(ledger, mode, stock), TRIALS)))
        out.append(("cycles", mode, g.table(m.cycles_table(report, mode), CYCLE)))
    if {k: {v: t.num_rows for label, v, t in out if k == label} for k in m.COUNTS} != m.COUNTS:
        raise ValueError("Incomplete observations")
    return d, stock, out


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, stock, output = content()
    for name, split, table in output:
        package.store(pkg, name, split, split, table)
        if name == "trials":
            base.partition(
                pkg, "states", split, arrays(root.resolve(strict=True), table, stock), g.STATES
            )
    pkg.finish(
        CARD, "AtomPile Repair Cycles", "cycles", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    db = m.evidence(dest, sha256=pin)
    if pkg.totals != db.counts:
        raise ValueError("Missing history tables")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def audit(db, d, stock):
    total = 0
    seen = set()
    sites = 0
    for mode in m.MODES:
        count = 0
        for trial in m.trials(db, mode, d):
            for point in m.points(db, trial, stock=stock, docs=d):
                count += 1
                sites += len(point.data)
                seen.add(point.record["state_sha256"])
        if count != db.counts["states"][mode]:
            raise ValueError("Incomplete cycle inventory")
        total += count
    return dict(states=total, unique=len(seen), atom_records=sites)


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed provenance")
    db = m.evidence(folder, sha256=sha)
    d, stock, output = content()
    for name, split, table in output:
        earlier.same(db, name, split, table)
    if m.plans(db) != d or m.inventory(db, d) != stock:
        raise ValueError("Mismatched material")
    visits = m.replay(db)
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        **audit(db, d, stock),
        tested=visits["requests"],
        passes={
            role: {mode: path["summary"]["passed"] for mode, path in row["paths"].items()}
            for role, row in visits["results"].items()
        },
        full=visits["full"],
        stable=visits["stable"],
    )
