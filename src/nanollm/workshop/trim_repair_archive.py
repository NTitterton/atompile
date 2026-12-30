"""Export new trimmed bodies and selected constant-mass swaps at 1,070 pN nm."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile import trim_repairs as m
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import service_archive as baseline
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT, encoded

f, st, g = baseline.f, baseline.st, baseline.g
archive = baseline.archive
NAME = m.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/trim-repairs.md")
RECEIPT = Path("reports/trim-repairs-dataset.json")
PROOF = Path("reports/trim-repairs-audit.json")
RULES = tuple(k[6:] for k in m.PLANS.values() if k.startswith("rules-"))
DOCS = tuple(k for k in m.PLANS.values() if not k.startswith("rules-"))
RAW = ("trim-loads", "trim-exchange", "trim-drive", "service-motion")
MODS = (
    m,
    m.scores,
    m.transfer,
    m.task,
    m.grid,
    m.grid.e,
    m.task.earlier,
    m.task.game,
    m.task.q,
    m.task.task,
    baseline,
    *baseline.MODS,
)
OPTION = pa.schema(
    dict(
        parent=TEXT,
        move=INT,
        remove=pa.list_(pa.int32()),
        fill=pa.list_(pa.int32()),
        carbon_sha256=TEXT,
        estimate_ppm=LONG,
        forecast_mdeg=FLOAT,
        methods=pa.list_(TEXT),
        measured=TEXT,
    )
)
VOTE = pa.schema(
    dict(
        parent=TEXT,
        method=TEXT,
        gear=TEXT,
        move=INT,
        mass_mDa=LONG,
        before=INT,
        after=INT,
        returned=INT,
        gained=pa.list_(TEXT),
        lost=pa.list_(TEXT),
        repaired=BOOL,
        damaged=BOOL,
    )
)
COMPLIANCE = pa.schema(
    dict(
        gear=TEXT,
        series=TEXT,
        mass_mDa=LONG,
        signed=INT,
        resolved=INT,
        returned=INT,
        passed=BOOL,
        predicted=BOOL,
        margin_mdeg=FLOAT,
        motion=BOOL,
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
        if partial and k in {"drives", "repairs", "parents", "loads", "summary"}:
            continue
        path = files[title + ".json"]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing comparison plan")
        entries.append(dict(name=k, sha256=digest(path), content=path.read_bytes().decode()))
    d = {v["name"]: json.loads(v["content"]) for v in entries}
    pins = {v["name"]: v["sha256"] for v in entries}
    m.check(d, pins, partial=partial)
    return d, pins, g.table(entries, g.PLANS)


def geometry(d):
    driver, body = f.c.stock()
    stock = {"S8": g.rotor("S8", driver, f.c.mass(driver.atoms))}
    seen = set()
    for part in m.PARTS:
        for key, row in m.drawings(d, part).items():
            build = body.build(row["removed"])
            mesh = f.parts.Mesh(driver, build.part)
            check = f.describe(f.Rig(key, mesh))
            if (
                any(row[k] != v for k, v in check.items())
                or m.grid.e.stamp(row["removed"]) != row["carbon_sha256"]
                or len(build.caps) != row["caps"]
                or row["center_change_A"] != build.checks["center_change_angstrom"]
                or row["follower"] in seen
            ):
                raise ValueError("Changed geometry or cut")
            seen.add(row["follower"])
            stock[key] = g.rotor(key, build.part, check["mass_mDa"])
    return stock


def trials(raw, stock, part):
    offset = 0
    for name, x in sorted(raw.items()):
        rotor = stock[name]
        n = sum(q["record"] is not None for *_, q in st.sequence("service", x))
        yield dict(
            study=part,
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
            relative = Path(
                "trim-loads" if trial["study"] == "trims" else "trim-exchange", *ref.parts[1:]
            )
            values = g.earlier.static(root, relative, stock[gear], item["record"])
            yield dict(gear=gear, level="middle", step=label, phase=phase, **values)


def make():
    d, pins, settings = plans()
    stock = geometry(d)
    output = [
        ("plans", "settings", settings),
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        ("options", "offers", g.table(m.options(d), OPTION)),
    ]
    items, hits = {}, {}
    for part, source in (("trims", "loads"), ("repairs", "repairs")):
        raw = baseline.read(m.PLANS[source], d[source], "raw")
        items[part] = g.table(trials(raw, stock, part), g.TRIALS)
        hits[part] = m.static(d, pins, part, raw)
        output.extend(
            [
                ("trials", part, items[part]),
                ("loads", part, g.table(m.reference.signed(hits[part]), g.LOADS)),
            ]
        )
    trim, repair = m.decide(d, hits)
    readings = baseline.read("trim-drive", d["drives"])
    drive = m.matrix(d, readings)
    reference = baseline.read("service-motion", d["parents"])
    previous = m.grid.launches.matrix(d["parents"]["drawings"], m.settings(d), reference)
    joint = m.scores.grade(d["plan"], d["loads"], previous, drive)
    if any(m.encode(d["summary"][k]) != m.encode(v) for k, v in joint.items()):
        raise ValueError("Different rankings")
    output.extend(
        [
            ("decisions", "selected", g.table(m.decision_rows(repair), VOTE)),
            ("compliance", "middle", g.table(m.compliance_rows(hits, trim["drive"]), COMPLIANCE)),
            ("launches", "trims", g.table(m.reference.launches(readings, drive), baseline.LAUNCH)),
            ("paired", "trims", g.table(m.reference.decisions(drive), baseline.PAIR)),
            ("scores", "middle", g.table(m.score_rows(d, hits, drive), baseline.SCORES)),
        ]
    )
    counts = m.counts(len(drive))
    if {
        k: {q: r.num_rows for kt, q, r in output if kt == k} for k, _, _ in output
    } != counts or len(output) != sum(map(len, counts.values())):
        raise ValueError("Incomplete experiment")
    return d, stock, items, output


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    _, stock, items, output = make()
    for name, part, table in output:
        package.store(pkg, name, part, part, table)
    root = root.resolve(strict=True)
    for part, records in items.items():
        baseline.base.partition(pkg, "states", part, arrays(root, records, stock), g.STATES)
    pkg.finish(
        CARD, "AtomPile Trim Repairs", "compliance", {k: turn_live.CAD[k] for k in ("S8", "H16")}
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
        baseline.earlier.same(db, key, part, table)
    if m.plans(db)[0] != d or m.inventory(db, d) != stock:
        raise ValueError("Changed geometry")
    results = m.replay(db)
    atom_records = 0
    states = {}
    for part in m.PARTS:
        n = 0
        for trial in m.trials(db, part):
            for point in m.points(db, trial, stock=stock):
                n += 1
                atom_records += len(point.data)
        states[part] = n
    if states != db.counts["states"]:
        raise ValueError("Missing saved state")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        states=states,
        atom_records=atom_records,
        rotor_atoms=sum(len(x["atomic_numbers"]) for x in stock.values()),
        launches=db.counts["launches"]["trims"],
        primary=results["static"]["passes"],
        selected=results["static"]["drive"],
        repaired=results["exchange"]["repaired"],
    )
