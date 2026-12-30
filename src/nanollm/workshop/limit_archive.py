"""Archive every signed deflection, release and tolerance check on six free-rim panels."""

from __future__ import annotations

import json
from pathlib import Path

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import limit_rows as g
from . import signal_archive as base

api, p, archive = g.a, g.p, g.p.archive
NAME = "rim-limits"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/rim-limits.md")
RECEIPT = Path("reports/rim-limits-dataset.json")
PROOF = Path("reports/rim-limits-audit.json")
REPORTS = (*g.PLAN_NAMES.values(), *g.FILES.values(), "path-openings")
RULES = (*g.FILES.values(), "shared-load", "rim-arcs")
RAW = (*(file + ".json.gz" for file in g.FILES.values()), "load-paths-search.json.gz")


def sources():
    return {
        **{"rules-" + k + ".json": p.C / (k + ".json") for k in RULES},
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
    h = api.rt.state
    modules = (
        api,
        g.st,
        api.signals,
        api.op,
        api.conditioned,
        api.paths,
        api.service,
        api.rt,
        api.precision,
        g.st.atoms,
        h,
        h.release,
        h.test,
        h.design,
        g.st.free_states,
        h.design.rim_responses,
        g,
        g.f,
        g.f.c,
        g.earlier,
        base,
        earlier,
        p,
        archive,
        package,
        turn_live,
    )
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in modules},
        raw={k: digest(p.R / k) for k in RAW},
    )


def content():
    plans = g.table(g.documents(), g.PLANS)
    docs = {z["name"]: json.loads(z["content"]) for z in plans.to_pylist()}
    stock = g.bodies(docs)
    primary = [
        ("rotors", "geometry", g.table(stock.values(), g.earlier.ROTORS)),
        ("plans", "settings", plans),
        ("proposals", "search", g.table(g.proposals(), g.PROPOSALS)),
    ]
    return docs, stock, primary


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    folder = root.resolve(strict=True)
    docs, stock, primary = content()
    for name, split, table in primary:
        package.store(pkg, name, split, split, table)
    for study in api.STUDIES:
        trials, loads = g.series(study, docs, stock)
        package.store(pkg, "trials", study, study, trials)
        package.store(pkg, "loads", study, study, loads)
        base.partition(pkg, "states", study, g.arrays(folder, trials, stock), g.STATES)
    pkg.finish(CARD, "AtomPile Rim Limits", "loads", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    pin = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=pin)
    if pkg.totals != db.counts:
        raise ValueError("Missing measurements")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def verify(db, study, docs, stock):
    trials, loads = g.series(study, docs, stock)
    earlier.same(db, "trials", study, trials)
    earlier.same(db, "loads", study, loads)
    recovered = api.grade(db, study)
    expected = p.report(g.FILES[study])
    if any(expected[k] != v for k, v in recovered.items()):
        raise ValueError("Wrong replay result")
    sites = count = 0
    hashes = set()
    for trial in api.trials(db, study):
        for point in g.st.points(db, trial, stock=stock, docs=docs):
            hashes.add(point.record["state_sha256"])
            count += 1
            sites += len(point.data)
    if count != db.counts["states"].get(study, 0):
        raise ValueError("Missing states")
    return dict(states=count, sites=sites, unique=len(hashes))


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed rules or reports")
    db = api.evidence(folder, sha256=sha)
    docs, stock, primary = content()
    for name, split, table in primary:
        earlier.same(db, name, split, table)
    if docs != api.plans(db) or stock != g.st.inventory(db):
        raise ValueError("Different assignments or drawings")
    results = {}
    for study in api.STUDIES:
        results[study] = verify(db, study, docs, stock)
        print(study, results[study], flush=True)
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        panels=results,
        proposals=api.selection(db),
        states=sum(t["states"] for t in results.values()),
        atom_records=sum(t["sites"] for t in results.values()),
    )
