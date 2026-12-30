"""Rebuild practice gear shapes, audit all saved atomic data and grade the matched studies."""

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

from . import balanced_drawings as g
from . import balanced_launches as drive
from . import elastic_archive as earlier

api, p, archive = g.api, g.p, g.p.archive
NAME = "balanced-gears"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/balanced-gears.md")
RECEIPT = Path("reports/balanced-gears-dataset.json")
PROOF = Path("reports/balanced-gears-audit.json")
REPORTS = (
    "five-chains",
    "five-chains-loads",
    "five-chains-audit",
    "five-chains-results",
    "balanced-rim-plan",
    "balanced-rim-loads",
    "balanced-rim-audit",
    "balanced-rim",
    "force-choices-plan",
    "force-choices-audit",
    "force-choices",
    "small-rim-plan",
    "paired-chains-plan",
    "paired-chains-audit",
    "paired-chains",
    "two-rims-plan",
    "two-rims-audit",
    "two-rims",
    "compact-drive-plan",
    "compact-drive-motion",
    "compact-drive",
)
RAW = (
    "balanced-rim-cuts.json.gz",
    "balanced-rim-loads.json.gz",
    "force-choices.json.gz",
    "paired-chains.json.gz",
    "two-rims.json.gz",
    "compact-drive.json.gz",
)


def sources():
    return {
        "rules-five-loads.json": drive.run.f.CONFIG,
        **{"rules-" + k + ".json": p.C / (k + ".json") for k in api.RULES},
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
        api.decision,
        api.five,
        api.five.r,
        api.forces,
        api.two_rims,
        drive,
        drive.signals,
        drive.run,
        drive.reader,
        drive.reader.rim_results,
        drive.reader.joint,
        drive.reader.joint.rim,
        drive.reader.joint.power,
        api.rims,
        api.rims.geo,
        api.rims.carve,
        api.rims.core,
        api.regrow_results,
        api.rim_responses,
        api.e,
        api.e.compliance,
        api.e.gear_states,
        api.e.sector_tables,
        earlier,
        p,
        g,
        g.bases,
        g.bases.d,
        g.bases.d.f,
        archive,
        package,
        turn_live,
    )
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(f) for k, f in sources().items()},
        scripts={mod.__name__: digest(Path(mod.__file__)) for mod in modules},
        raw={k: digest(p.R / k) for k in RAW},
    )


def selections():
    stock = api.Stock(*(t.to_pylist() for t in g.stock()))
    choices = g.plans()
    return list(g.drawings(stock, choices, g.attempts(choices)[1]))


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in g.tables():
        package.store(pkg, name, split, split, table)
    for name, split, table in drive.tables():
        package.store(pkg, name, split, split, table)
    drawings = selections()
    base = root.resolve(strict=True)
    for study in api.STUDIES:
        series = list(g.runs(drawings, study))
        trials, readings = g.measurements(series)
        for label, items in (("trials", trials), ("readings", readings)):
            package.store(pkg, label, study, study, items)
        for i, entry in enumerate(series):
            data = pa.Table.from_pylist(list(entry.states(base)), schema=p.STATES)
            if len(data) != entry.trial["saved"]:
                raise ValueError("Missing frame")
            if len(data):
                package.store(pkg, "states", study, f"{study}-{i:03d}", data)
        print(study, len(trials), len(readings), flush=True)
    pkg.finish(
        CARD, "AtomPile Balanced Gears", "trials", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=sha)
    if db.counts != pkg.totals:
        raise ValueError("Changed table sizes")
    return dict(
        **integrity.verify(dest, sha256=sha), counts=db.counts, card=digest(CARD), **details()
    )


def audit(db, stock, drawings, study, seen):
    trials, readings = g.measurements(list(g.runs(drawings, study)))
    earlier.same(db, "trials", study, trials)
    earlier.same(db, "readings", study, readings)
    metrics = api.summaries(db, study)
    before = p.report(g.GROUPS[study])
    if any(before[k] != v for k, v in metrics.items()):
        raise ValueError("Earlier conclusions changed")
    counts = Counter()
    for trial in api.trials(db, study):
        seen["followers"].add(trial["follower"])
        counts["trials"] += 1
        counts[json.loads(trial["result_json"])["status"]] += 1
        for point in api.points(db, trial, stock=stock):
            row = point.record
            seen["states"].add(row["state_sha256"])
            key = (trial["follower"], trial["field"], row["index"])
            if key in seen["by_pose"]:
                counts["reused"] += 1
            if seen["by_pose"].setdefault(key, row["state_sha256"]) != row["state_sha256"]:
                raise ValueError("Different earlier control state")
            counts["states"] += 1
            counts["sites"] += len(point.data)
            counts["returns"] += int(row["index"] > 0 and row["torque_pN_nm"] == 0)
    if counts["states"] != len(readings):
        raise ValueError("Lost state")
    print(study, dict(counts), flush=True)
    return dict(counts)


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed study inputs")
    db = api.evidence(folder, sha256=sha)
    expected = set()
    for name, split, t in g.tables():
        earlier.same(db, name, split, t)
        expected.add((name, split))
    for name, split, table in drive.tables():
        earlier.same(db, name, split, table)
        expected.add((name, split))
    stock = api.Stock.read(db)
    cfg, plans = api.inputs(db)
    if cfg != g.settings() or plans != g.plans():
        raise ValueError("Changed design brief")
    chosen = api.inventory(api.rows(db, "attempts", "compact"), plans)
    drawings = selections()
    for item in drawings:
        if item["study"] == "compact" and item["body_carbons"] != chosen[item["id"]]:
            raise ValueError("Different balanced interior")
    seen = dict(states=set(), followers=set(), by_pose={})
    findings = {}
    for study in api.STUDIES:
        findings[study] = audit(db, stock, drawings, study, seen)
        expected.update((label, study) for label in ("trials", "readings", "states"))
    if (
        expected != {(v["config"], v["split"]) for v in db.tables()}
        or len(seen["followers"]) != 123
    ):
        raise ValueError("Different measured designs")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        findings=findings,
        states=sum(v["states"] for v in findings.values()),
        atom_records=sum(v["sites"] for v in findings.values()),
        unique_states=len(seen["states"]),
        unique_drawings=len(seen["followers"]),
        paired=api.compare(db),
        drive=drive.check(db),
    )
