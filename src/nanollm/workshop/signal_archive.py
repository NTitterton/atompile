"""Release simultaneous forces and thermal traces as a portable set of grouped measurements."""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import elastic_archive as earlier
from . import signal_rows as g

api, p, archive = g.api, g.p, g.p.archive
NAME = "rim-signals"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/rim-signals.md")
RECEIPT = Path("reports/rim-signals-dataset.json")
PROOF = Path("reports/rim-signals-audit.json")
REPORTS = (
    "warm-rim-plan",
    "warm-rim-audit",
    "warm-rim",
    "shared-load-plan",
    "shared-load",
    "rim-arcs-plan",
)
RULES = ("warm-rim", "shared-load", "rim-arcs", "sector-flex")
RAW = ("shared-load.json.gz", "warm-rim-samples.jsonl.gz")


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
    h = api.shared_states
    modules = (
        api,
        api.rim_traces,
        api.atoms,
        api.warm_rim,
        h,
        h.release,
        h.test,
        h.design,
        h.design.free_states,
        h.design.rim_responses,
        g,
        g.s,
        g.s.points,
        g.w,
        g.w.p,
        g.w.m,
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


def fixed(body):
    yield "rotors", "geometry", g.table(body, g.ROTORS)
    yield "plans", "settings", g.protocol()


def phases():
    cfg, _, cases = g.series_inputs()
    branches, samples = g.series(cfg, cases)
    cycles, loads, records = g.loads()
    data = [
        ("branches", "transient", branches),
        ("samples", "transient", samples),
        ("cycles", "shared", cycles),
        ("loads", "shared", loads),
    ]
    return cases, records, data


def partition(pkg, label, split, seq, form):
    """Keep eight complete states together. Ordinals span shard boundaries."""
    it = iter(seq)
    count = 0
    while batch := list(itertools.islice(it, 8)):
        package.store(pkg, label, split, f"{split}-{count:04d}", g.table(batch, form))
        count += len(batch)
    print(label, count, flush=True)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    folder = root.resolve(strict=True)
    body = list(g.bodies())
    cases, records, data = phases()
    for name, split, table in [*fixed(body), *data]:
        package.store(pkg, name, split, split, table)
    for study in api.STUDIES:
        package.store(pkg, "starts", study, study, g.table(g.starts(folder, body, study), g.STARTS))
    partition(pkg, "endpoints", "transient", g.signals(folder, body, cases), g.ENDPOINTS)
    partition(pkg, "states", "shared", g.steady(folder, body, records), g.STATES)
    pkg.finish(
        CARD, "AtomPile Rim Signals", "samples", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    pin = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=pin)
    if db.counts != pkg.totals:
        raise ValueError("Unexpected count")
    return dict(
        **integrity.verify(dest, sha256=pin), counts=db.counts, card=digest(CARD), **details()
    )


def verify_temperature(db, cases):
    run = api.motions(db)
    if run[2] != cases:
        raise ValueError("Lost raw thermal data")
    recorded = p.report("warm-rim")
    proof = p.report("warm-rim-audit")
    if recorded["audit"] != hashlib.sha256(g.w.encode(proof)).hexdigest():
        raise ValueError("Unexpected thermal audit")
    trials = {(item["case"], item["branch"]) for item in proof["readings"]}
    if len(trials) != len(proof["readings"]) or proof["endpoints"] != len(trials):
        raise ValueError("Different terminal count")
    verdicts = api.rim_traces.assess(run)
    for name, row in verdicts.items():
        match = dict(row)
        match["starts"] = match.pop("preparations")
        if any(recorded["primary"][name][k] != v for k, v in match.items()):
            raise ValueError("Different observer score")
    count = sites = 0
    for job, name, state in api.endpoints(db, run):
        trials.remove((job["id"], name))
        count += 1
        sites += len(state)
    if (
        trials
        or proof["endpoint_bytes"] != sites * 72
        or proof["matched_files"] != count + db.counts["branches"]["transient"]
    ):
        raise ValueError("Incomplete thermal states")
    return dict(endpoints=count, sites=sites, observer=verdicts, steps=recorded["completed_steps"])


def verify_shared(db, records):
    _, actual, metrics = api.shared(db)
    if records != actual:
        raise ValueError("Different assignments")
    expected = p.report("shared-load")
    if any(expected[k] != v for k, v in metrics.items()):
        raise ValueError("Different recovery totals")
    count = sites = 0
    identity = set()
    for row, state in api.load_points(db):
        count += 1
        sites += len(state)
        identity.add(row["state_sha256"])
    if count != metrics["loads"] - metrics["status"].get("stopped", 0) + metrics["releases"]:
        raise ValueError("Wrong number of saved states")
    return dict(
        states=count,
        unique=len(identity),
        sites=sites,
        assignments=expected["unique"],
        loads=metrics["loads"],
        returns=metrics["returns"],
        passed=metrics["passed"],
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different report or protocol")
    db = api.evidence(folder, sha256=sha)
    expected = {("starts", k) for k in api.STUDIES}
    cases, records, data = phases()
    for name, split, table in [*fixed(list(g.bodies())), *data]:
        earlier.same(db, name, split, table)
        expected.add((name, split))
    match = api.matched(db)
    heat = verify_temperature(db, cases)
    free = verify_shared(db, records)
    if heat["endpoints"]:
        expected.add(("endpoints", "transient"))
    if free["states"]:
        expected.add(("states", "shared"))
    if expected != {(v["config"], v["split"]) for v in db.tables()}:
        raise ValueError("Incomplete study or extra tables")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        matches=match,
        transient=heat,
        shared=free,
        states=heat["endpoints"] + free["states"],
        atom_records=heat["sites"] + free["sites"],
    )
