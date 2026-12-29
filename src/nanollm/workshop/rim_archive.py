"""Bundle the size and indexed-tooth trials, including failed attempts and shared IDs."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa

from atompile import gear_rims as api
from atompile import integrity
from atompile import rim_results as results
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import rim_drawings as design
from . import rim_measurements as signals

d, archive, scan = design.d, signals.base, signals.scan
NAME = "gear-rims"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/gear-rims.md")
RECEIPT = Path("reports/gear-rims-dataset.json")
PROOF = Path("reports/gear-rims-audit.json")


def sources():
    reports = (
        d.PLAN,
        d.CYCLES,
        d.AUDIT,
        d.TEST,
        d.RESULTS,
        scan.t.INVENTORY,
        scan.t.SUMMARY,
        scan.p.PICKS,
        scan.REPORT,
        signals.mixed.REPORT,
        signals.mixed.RESULTS,
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    rules = (d.CONFIG, scan.t.SPEC, d.f.CONFIG, archive.LIGHT)
    return {**{p.name: p for p in reports}, **{"rules-" + p.name: p for p in rules}}


def details():
    modules = (
        api,
        results,
        api.geo,
        api.carve,
        api.gear_states,
        api.search,
        api.core,
        results.five_loads,
        results.small_rim,
        results.small_rim.elastic,
        results.tooth_motion,
        design,
        signals,
        d,
        archive,
        scan,
        scan.t,
        scan.p,
        design.m,
        d.f,
        signals.mixed,
        signals.size,
        archive.two,
        package,
        turn_live,
    )
    raw = (
        d.TRACES,
        d.LAUNCHES,
        scan.t.TERMS,
        scan.RAW,
        signals.mixed.LAUNCHES,
        d.EARLIER,
        d.RELAXED,
        d.f.REUSED,
        d.CAD,
        d.BODIES,
        d.LIGHTER,
    )
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(p) for k, p in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in modules},
        raw={p.name: digest(p) for p in raw},
    )


def tables():
    yield from design.geometry()
    yield from signals.tasks()
    yield "equilibria", "mixed", signals.fields()
    yield from signals.drives()


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in tables():
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    trials, points, readings = signals.trials()
    for name, table in (("trials", trials), ("cycles", points)):
        package.store(pkg, name, "size", "size", table)
    saved = 0
    for j, t in enumerate(signals.states(root.resolve(strict=True), readings)):
        saved += len(t)
        package.store(pkg, "states", "size", f"size-{j:03d}", t)
    if saved != len(points):
        raise ValueError("Missing atomic frames")
    pkg.finish(CARD, "AtomPile Gear Rims", "layouts", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    sha = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=sha)
    if db.counts != pkg.totals:
        raise ValueError("Missing rows in manifest")
    return dict(
        **integrity.verify(dest, sha256=sha), **details(), counts=db.counts, card=digest(CARD)
    )


def same(db, name, split, expected):
    actual = pa.Table.from_batches(list(db.batches(name, split)))
    if not actual.equals(expected):
        raise ValueError("Changed " + name + "/" + split)


def geometry(db, library):
    parts = {}
    for row in api.rows(db, "parts", "geometry"):
        uid = row["id"]
        if uid in parts or row["follower"] != library.layouts[uid]["follower"]:
            raise ValueError("Different part or identity")
        drawing = library.drawing(uid)
        drawing.check(row)
        design.verify_sources(library.original, drawing)
        parts[uid] = row
    if set(parts) != set(library.layouts) - {api.REFERENCE}:
        raise ValueError("Missing final shape")
    library.drawing(api.REFERENCE).check(parts["963." + api.BODY])
    return parts


def state_inventory(readings, parts):
    """Require the recorded trial IDs, including any incomplete ones, to match the audit."""
    new = {k: v for k, v in readings.items() if not k.startswith("963.")}
    audit = d.read(d.AUDIT)
    doc = d.read(d.CYCLES)
    if set(new) != set(audit["drawings"]) or audit["cycles"] != digest(d.CYCLES):
        raise ValueError("Changed audited trials")
    raw = archive.compressed(d.TRACES, 6_000_000)
    if hashlib.sha256(d.c.encode(raw)).hexdigest() != doc["payload"]:
        raise ValueError("Changed elastic histories")
    sites = 0
    for name, points in new.items():
        n = len(parts[name]["atomic_numbers"])
        for i, (p, q) in enumerate(zip(points, audit["drawings"][name], strict=True)):
            if (
                p["index"] != i
                or q["index"] != i
                or q["sites"] != n
                or p["load_pN_nm"] != q["applied_pN_nm"]
            ):
                raise ValueError("State does not match force check")
            sites += n
    if sites != audit["atom_records"] or sum(map(len, new.values())) != audit["points"]:
        raise ValueError("Different number of verified measurements")
    return sites


def launches(db, library, study):
    """Rebuild the first available seated launch for each design, mount and starting pair."""
    names = {}
    counts = Counter()
    seen = set()
    for row in api.rows(db, "launches", study):
        counts["starts"] += 1
        for k in ("shared", "reused", "within_budget_pass"):
            counts[k] += int(row[k])
        if row["status"] == "unseated":
            counts["unseated"] += 1
            continue
        uid = row["body"]
        key = uid, row["mount"], row["opening"]
        if key not in seen:
            if uid not in names:
                names[uid] = library.drawing(uid)
            part = names[uid]
            record = part.launch(row)
            if len(record["atomic_numbers"]) != len(part.mesh.driver.atoms) + len(
                part.mesh.follower.atoms
            ):
                raise ValueError("Different pair size")
            seen.add(key)
        if row["status"] == "completed":
            stats = results.five_loads.brake.measurement(
                row, moment_da_a2=library.layouts[uid]["moment_Da_A2"]
            )
            for k, v in stats.items():
                if v is None:
                    if row[k] is not None:
                        raise ValueError("Extra result")
                else:
                    api.gear_states.close(row[k], v)
            counts["completed"] += 1
    if counts["reused"] != (256 if study == "size" else 0) or counts["shared"] != 128:
        raise ValueError("Wrong number of overlapping requests")
    return dict(counts, poses=len(seen))


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
            raise ValueError("Different provenance files")
    db = api.evidence(folder, sha256=sha)
    expected = {("states", "size"), ("trials", "size"), ("cycles", "size")}
    for name, kind, t in tables():
        same(db, name, kind, t)
        expected.add((name, kind))
        print("checked", name, kind, len(t), flush=True)
    if expected != {(t["config"], t["split"]) for t in db.tables()}:
        raise ValueError("Changed configuration or split")
    lib = api.Rims.read(db)
    parts = geometry(db, lib)
    optima = design.rebuild(lib, pa.Table.from_batches(list(db.batches("costs", "mixed"))))
    trials, cycles, readings = signals.trials()
    same(db, "trials", "size", trials)
    same(db, "cycles", "size", cycles)
    checked = state_inventory(readings, parts)
    sites = archive.verify_states(
        SimpleNamespace(original=parts), dict(readings=readings), api.rows(db, "states", "size")
    )
    if sites != sum(len(parts[k]["atomic_numbers"]) * len(v) for k, v in readings.items()):
        raise ValueError("Wrong number of atomic measurements")
    motion = results.assess(db)
    angle = results.stationary(db)
    drives = {k: launches(db, lib, k) for k in ("size", "mixed")}
    return dict(
        dataset=db.sha256,
        counts=db.counts,
        **details(),
        trials=len(readings),
        states=len(cycles),
        atom_records=sites,
        new_atom_records=checked,
        drawings=len(parts),
        stationary_drawings=len(angle),
        optima=optima,
        motion=drives,
        shared=motion["overlap"],
        distinct_starts=sum(v["starts"] for v in drives.values()) - motion["overlap"],
    )
