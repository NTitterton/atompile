"""Package all topology, energy, torque and repair records for Elastic Gears."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa

from atompile import elastic_gears as api
from atompile import elastic_search as history
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as archive
from . import elastic_diagnostics as diag
from . import elastic_paths as game
from . import elastic_points as points

NAME = "elastic-gears"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/elastic-gears.md")
RECEIPT = Path("reports/elastic-gears-dataset.json")
PROOF = Path("reports/elastic-gears-audit.json")
RULES = (
    "compliance",
    "lighter-gears",
    "material-swaps",
    "regrow",
    "sector-flex",
    "sector-restarts",
)
REPORTS = (
    "lighter-response",
    "lighter-response-audit",
    "lighter-gears",
    "swap-choices",
    "swap-twist",
    "regrow-start",
    "regrow-choices",
    "regrow-replay",
    "regrow",
    "regrow-audit",
    "regrow-results",
    "sector-flex-plan",
    "sector-reference",
    "sector-refined",
    "sector-minima",
    "sector-flex",
    "sector-flex-audit",
    "sector-flex-repeat",
    "sector-restarts-audit",
    "sector-restarts",
    "angle-guard",
    "lighter-guard",
    "torque-probes",
    "lighter-probes",
)
COMPRESSED = ("lighter-paths", "material-swaps", "regrow-paths", "sector-menus")


def sources():
    return {
        **{"rules-" + k + ".json": points.C / (k + ".json") for k in RULES},
        **{k + ".json": points.R / (k + ".json") for k in REPORTS},
        **{
            q.name: q
            for q in (
                Path("sources/catalog.json"),
                Path("sources/objects.csv"),
                Path("third_party/Diamond_Machine_Parts.LICENSE"),
            )
        },
    }


def details():
    modules = (
        api,
        history,
        archive,
        points,
        game,
        diag,
        api.gear_states,
        api.free_states,
        api.gear_bodies,
        api.sector_tables,
        api.compliance,
        api.sector_flex,
        game.m,
        game.tape,
        game.tape.sim,
        game.tape.r,
        archive.c,
        points.flex_panel,
        package,
        turn_live,
    )
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(p) for k, p in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in modules},
        raw={
            k: digest(points.R / k)
            for k in (
                *(n + ".json.gz" for n in COMPRESSED),
                "body-topology.json",
                "compliance.json",
            )
        },
    )


def tables():
    yield "rotors", "geometry", archive.rotors().slice(0, 3)
    for mode in game.METHODS:
        yield mode, "practice", game.evolution(mode)
    yield from game.records()
    yield from diag.observations()
    for name in points.LIMITS:
        settings = points.settings()[name]
        yield (
            "rules",
            ("arc" if name == "sector-flex" else "cycle"),
            pa.Table.from_pylist(
                [dict(settings_json=points.encoded(settings), history_sha256=None)],
                schema=game.RULES,
            ),
        )


def store_study(pkg, study, root):
    runs = list(points.runs(study))
    trials, scalars = points.measurements(runs)
    for name, table in (("trials", trials), ("readings", scalars)):
        package.store(pkg, name, study, study, table)
    for j, r in enumerate(runs):
        table = pa.Table.from_pylist(list(r.states(root)), schema=points.STATES)
        if len(table) != r.trial["saved"]:
            raise ValueError("Different state count")
        if len(table):
            package.store(pkg, "states", study, f"{study}-{j:03d}", table)
    print(study, len(runs), len(scalars), flush=True)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in tables():
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    root = root.resolve(strict=True)
    for study in api.STUDIES:
        store_study(pkg, study, root)
    pkg.finish(
        CARD, "AtomPile Elastic Gears", "trials", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    trial = api.evidence(dest, sha256=sha)
    if trial.counts != pkg.totals:
        raise ValueError("Missing records in manifest")
    return dict(
        **integrity.verify(dest, sha256=sha), **details(), counts=trial.counts, card=digest(CARD)
    )


def same(db, name, split, table):
    actual = pa.Table.from_batches(list(db.batches(name, split)))
    if not actual.equals(table):
        raise ValueError("Different table " + name + "/" + split)


def repetitions(trials, readings, record, audit):
    """Match each complete or partial state sequence to the original byte comparison."""
    entries = {q["id"]: q for q in trials}
    partial = {
        k: dict(failure=q["failure"], partial=q["saved"])
        for k, q in entries.items()
        if q["failure"] is not None
    }
    measured = [
        (r["id"], r["step"] + ".bin", 48 * entries[r["id"]]["sites"], r["state_sha256"])
        for r in readings
    ]
    if (
        record["inputs"] != audit["inputs"]
        or record["measurements"] != audit["measurements"]
        or len(entries) != len(trials)
        or set(entries) != set(audit["states"])
        or record["partial"] != partial
        or record["states"] != len(measured)
        or sum(r[2] for r in measured) != record["state_bytes"]
        or hashlib.sha256(archive.c.encode(measured)).hexdigest() != record["states_sha256"]
    ):
        raise ValueError("Different repeated state inventory")


def verify_study(db, stock, study, settings):
    trials, scalars = points.measurements(list(points.runs(study)))
    same(db, "trials", study, trials)
    same(db, "readings", study, scalars)
    if study == "direct":
        repetitions(
            trials.to_pylist(),
            scalars.to_pylist(),
            points.report("sector-flex-repeat"),
            points.report("sector-flex-audit"),
        )
    report = Counter()
    labels = []
    for q in api.trials(db, study):
        report["gears"] += 1
        obs = api.inspect_readings(q, list(api.subset(db, "readings", q)))
        if api.grade(q, obs, settings) != json.loads(q["result_json"]):
            raise ValueError("Different result from the public readings")
        labels.append(q["carbon_sha256"])
        for point in api.points(db, q, stock=stock):
            report["states"] += 1
            report["sites"] += len(point.data)
            report["checked"] += int(point.diagnostics is not None)
    if report["states"] != len(scalars) or report["gears"] != len(trials):
        raise ValueError("Incomplete study")
    return dict(report), labels


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
            raise ValueError("Different source records")
    db = api.evidence(folder, sha256=sha)
    expected = {("states", s) for s in api.STUDIES}
    for name, split, t in tables():
        same(db, name, split, t)
        expected.add((name, split))
    stock = api.sector_tables.Stock.read(db)
    settings = api.conditions(db)
    if settings != points.settings():
        raise ValueError("Different measurement rules")
    findings = {}
    groups = set()
    for study in api.STUDIES:
        found, shapes = verify_study(db, stock, study, settings)
        findings[study] = found
        groups.update(shapes)
        expected.update({("trials", study), ("readings", study)})
        print("verified", study, found, flush=True)
    if expected != {(t["config"], t["split"]) for t in db.tables()}:
        raise ValueError("Unexpected tables")
    lineup = history.steps(db)
    if {k + "." + p: t.summary() for (k, p), t in lineup.items()} != points.report(
        "regrow-choices"
    )["paths"]:
        raise ValueError("Different repair trajectories")
    return dict(
        dataset=db.sha256,
        counts=db.counts,
        **details(),
        findings=findings,
        states=sum(x["states"] for x in findings.values()),
        atom_records=sum(x["sites"] for x in findings.values()),
        unique_endpoints=len(groups),
        repairs=len(lineup),
    )
