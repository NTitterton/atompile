"""Assemble a standalone recovery archive and verify all trajectories without LAMMPS."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import response_points as points

api, edits, archive, p = points.api, points.edits, points.p.archive, points.p
NAME = "rim-responses"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/rim-responses.md")
RECEIPT = Path("reports/rim-responses-dataset.json")
PROOF = Path("reports/rim-responses-audit.json")
REPORTS = (
    "reinforce",
    "reinforce-loads",
    "reinforce-audit",
    "reinforce-results",
    "reinforce-guard",
    "rim-release-plan",
    "rim-release-audit",
    "rim-recovery",
    "rim-arcs-plan",
    "rim-arcs",
    "sector-flex-plan",
    "sector-flex-audit",
    "sector-restarts-audit",
    "lighter-gears",
    "lighter-response",
)


def sources():
    return {
        **{"rules-" + k + ".json": p.C / (k + ".json") for k in points.FILES},
        **{k + ".json": p.R / (k + ".json") for k in REPORTS},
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
    modules = (
        api,
        edits,
        edits.policy,
        api.regrow_results,
        api.rim_arcs,
        api.rim_recovery,
        api.e,
        api.e.compliance,
        api.e.gear_states,
        api.e.free_states,
        api.e.gear_bodies,
        api.e.sector_tables,
        api.e.sector_flex,
        earlier,
        p,
        p.flex_panel,
        points,
        archive,
        package,
        turn_live,
    )
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(f) for k, f in sources().items()},
        scripts={mod.__name__: digest(Path(mod.__file__)) for mod in modules},
        raw={
            k: digest(p.R / k)
            for k in ("reinforce.json.gz", "rim-arcs.json.gz", "sector-menus.json.gz")
        },
    )


def tables():
    yield "rotors", "geometry", archive.rotors().slice(0, 3)
    yield from points.proposals()
    yield (
        "rules",
        "settings",
        pa.Table.from_pylist(
            [dict(study=k, settings_json=points.encoded(v)) for k, v in points.settings().items()],
            schema=points.RULES,
        ),
    )


def store_study(pkg, study, root):
    series = list(points.runs(study))
    trials, readings = points.measurements(series)
    for name, t in (("trials", trials), ("readings", readings)):
        package.store(pkg, name, study, study, t)
    for i, entry in enumerate(series):
        table = pa.Table.from_pylist(list(entry.states(root)), schema=p.STATES)
        if len(table) != entry.trial["saved"]:
            raise ValueError("Missing frames")
        if len(table):
            package.store(pkg, "states", study, f"{study}-{i:03d}", table)
    print(study, len(trials), len(readings), flush=True)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in tables():
        package.store(pkg, name, split, split, table)
    base = root.resolve(strict=True)
    for study in api.STUDIES:
        store_study(pkg, study, base)
    pkg.finish(
        CARD, "AtomPile Rim Responses", "trials", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=sha)
    if db.counts != pkg.totals:
        raise ValueError("Wrong table coverage")
    return dict(
        **integrity.verify(dest, sha256=sha), counts=db.counts, card=digest(CARD), **details()
    )


def verify_study(db, stock, rules, study):
    series = list(points.runs(study))
    trials, readings = points.measurements(series)
    earlier.same(db, "trials", study, trials)
    earlier.same(db, "readings", study, readings)
    labels = set()
    flux = Counter()
    grades = {}
    states = []
    for trial in api.trials(db, study):
        records = list(api.e.subset(db, "readings", trial))
        result = api.grade(trial, records, rules)
        if result != json.loads(trial["result_json"]):
            raise ValueError("Different reconstructed decision")
        grades[trial["id"]] = result
        labels.add(trial["carbon_sha256"])
        flux["trials"] += 1
        flux["source_or_cycle_stops"] += int(trial["failure"] is not None)
        flux["branch_stops"] += len(json.loads(trial["stops_json"]))
        for point in api.points(db, trial, stock=stock):
            states.append(point.record["state_sha256"])
            flux["states"] += 1
            flux["sites"] += len(point.data)
            if point.record["step"].endswith(".off"):
                flux["releases"] += 1
            elif study in api.PREVIOUS:
                flux["reused"] += 1
    if len(grades) != len(trials) or len(states) != len(readings):
        raise ValueError("Incomplete measurements")
    if study in api.PREVIOUS:
        summary = p.report("rim-recovery")["outcomes"][study]
        if any(summary[k] != v for k, v in api.rim_recovery.aggregate(grades).items()):
            raise ValueError("Incorrect paired returns")
    if study == api.ARC and grades != p.report("rim-arcs")["grades"]:
        raise ValueError("Changed local return scores")
    if (
        study == "travel"
        and Counter(x["status"] for x in grades.values()) != p.report("reinforce-guard")["statuses"]
    ):
        raise ValueError("Different travel scores")
    print("checked", study, dict(flux), flush=True)
    return dict(flux), labels, states


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(src) for k, src in sources().items()):
            raise ValueError("Wrong source files")
    db = api.evidence(folder, sha256=sha)
    expected = set()
    for name, split, table in tables():
        earlier.same(db, name, split, table)
        expected.add((name, split))
    rules = api.conditions(db)
    stock = api.e.sector_tables.Stock.read(db)
    if rules != points.settings():
        raise ValueError("Wrong response protocol")
    summary = edits.scores(db)
    original = p.report("reinforce-results")
    if any(original[k] != v for k, v in summary.items()):
        raise ValueError("Different nominations or lightest pass")
    findings = {}
    designs = set()
    seen = set()
    for study in api.STUDIES:
        finding, labels, states = verify_study(db, stock, rules, study)
        findings[study] = finding
        designs.update(labels)
        seen.update(states)
        expected.update((label, study) for label in ("trials", "readings", "states"))
    if expected != {(item["config"], item["split"]) for item in db.tables()}:
        raise ValueError("Additional measurements")
    return dict(
        dataset=db.sha256,
        counts=db.counts,
        findings=findings,
        **details(),
        states=sum(t["states"] for t in findings.values()),
        unique_states=len(seen),
        atom_records=sum(t["sites"] for t in findings.values()),
        bodies=len(designs),
        releases=sum(t.get("releases", 0) for t in findings.values()),
        elastic_origins=sum(t.get("reused", 0) for t in findings.values()),
    )
