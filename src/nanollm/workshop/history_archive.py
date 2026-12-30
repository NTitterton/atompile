"""Preserve histories, preparations, failed probes and sampled potential-energy paths."""

from __future__ import annotations

from itertools import islice
from pathlib import Path

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import history_forces as force
from . import history_rows as g

st, h, p, archive = g.st, g.h, g.p, g.p.archive
NAME = "rim-histories"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/rim-histories.md")
RECEIPT = Path("reports/rim-histories-dataset.json")
PROOF = Path("reports/rim-histories-audit.json")
REPORTS = (
    "rim-responses-dataset",
    "rim-responses-audit",
    "sector-flex-audit",
    "sector-restarts-audit",
    "rim-release-plan",
    "rim-release-audit",
    "rim-recovery",
    "shape-change-plan",
    "rim-reversal",
    "shape-change",
)
RAW = ("rim-reversal.json.gz", "shape-change.json.gz")
RULES = ("sector-flex", "rim-reversal", "shape-change")


def sources():
    return {
        **{"rules-" + k + ".json": g.C / (k + ".json") for k in RULES},
        **{k + ".json": g.R / (k + ".json") for k in REPORTS},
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
        h,
        st,
        h.pulses,
        h.pulses.r,
        h.paths,
        h.signals,
        st.prior,
        st.gear,
        st.gear_states,
        st.free_states,
        g,
        force,
        g.common,
        p,
        earlier,
        archive,
        package,
        turn_live,
    )
    return dict(
        parent=h.ORIGINAL,
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in modules},
        raw={k: digest(g.R / k) for k in RAW},
    )


def chunks(pkg, pairs, phase, index):
    """Never require more than a slice of a full 65-state path to stage one shard."""
    it = iter(pairs)
    part = 0
    while batch := list(islice(it, 22)):
        key = f"{phase}-{index:03d}-{part:02d}"
        package.store(pkg, "states", phase, key, g.array_table(batch))
        part += 1


def prepare(dest, root, responses, sampler, library):
    db = g.original.evidence(responses, sha256=h.ORIGINAL)
    fixed, limits, headers, selected, arms, curves = g.metadata()
    drawings, starts = g.origins(db, headers, limits, selected)
    items = {key: value[0] for key, value in starts.items()}
    folder = root.resolve(strict=True)
    sim = force.setup(sampler, library)
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in g.scalars(fixed, limits, headers, drawings, items, arms, curves):
        package.store(pkg, name, split, split, table)
    for i, uid in enumerate(headers):
        item, data = starts[uid]
        rotor = drawings[item["drawing"]]
        _, line = st.origins(item, rotor, limits, g.reference(item, data))
        chunks(pkg, g.reference(item, data), "origin", i)
        chunks(pkg, g.branches(folder, item, arms[uid]), "pulse", i)
        for phase, series in force.generate(
            sampler, sim, library, folder, rotor, item, line, curves[uid]
        ):
            chunks(pkg, series, phase, i)
        print("verified", i + 1, "of", len(headers), uid, flush=True)
    pkg.finish(
        CARD, "AtomPile Rim Histories", "trials", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    trial = h.evidence(dest, sha256=pin)
    if pkg.totals != trial.counts:
        raise ValueError("Missing records")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=trial.counts, card=digest(CARD), **details()
    )


def preparations(db, headers):
    excluded = {
        "first_origin",
        "first_branches",
        "branch_count",
        "first_pulse",
        "pulse_count",
        "first_path",
        "stop",
        "knots_json",
    }
    items = {r["history"]: {k: v for k, v in r.items() if k not in excluded} for r in h.trials(db)}
    if list(items) != list(headers):
        raise ValueError("Different history order")
    g.ancestry(items)
    return items


def outcomes(db):
    reports = h.score(db)
    counts = {}
    for key, name in [("pulses", "rim-reversal"), ("paths", "shape-change")]:
        report = p.report(name)
        if any(report[k] != v for k, v in reports[key].items()):
            raise ValueError("Changed verdict in " + name)
        counts[key] = reports[key]["counts"]
    return counts


def arrays(db, stock, limits):
    trials = h.trials(db)
    combined = set()
    summary = {}
    for phase in h.PHASES:
        sites = count = 0
        hashes = set()
        for item in trials:
            for point in st.points(db, item, phase, stock=stock, limits=limits):
                hashes.add(point.record["state_sha256"])
                count += 1
                sites += len(point.data)
        if count != db.counts["states"].get(phase, 0):
            raise ValueError("Missing coordinates or forces")
        summary[phase] = dict(states=count, sites=sites, unique=len(hashes))
        combined.update(hashes)
        print(phase, summary[phase], flush=True)
    return dict(
        panels=summary,
        states=sum(t["states"] for t in summary.values()),
        atom_records=sum(t["sites"] for t in summary.values()),
        unique_states=len(combined),
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Changed rules or reports")
    db = h.evidence(folder, sha256=sha)
    fixed, limits, headers, selected, arms, curves = g.metadata()
    drawings = st.inventory(db)
    items = preparations(db, headers)
    expected = set()
    for name, split, table in g.scalars(fixed, limits, headers, drawings, items, arms, curves):
        earlier.same(db, name, split, table)
        expected.add((name, split))
    expected.update(("states", k) for k in db.counts["states"])
    if expected != {(q["config"], q["split"]) for q in db.tables()}:
        raise ValueError("Unexpected table")
    if h.protocol(db) != (limits, headers, selected):
        raise ValueError("Different sample plan")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        outcomes=outcomes(db),
        **arrays(db, drawings, limits),
    )
