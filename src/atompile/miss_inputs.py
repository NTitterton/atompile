"""Signed spring questions for the three frozen repair ballots. Read no new force reports."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import bridge_forces as bridges
from . import first_miss as m
from . import restore_loads as rf
from . import support_forces as fs
from .fetch import digest

p, r = m.p, rf.r
SCHEDULE = "986c9edf2277e6564e143c49fddad9ea7d957b3e645237e55952a703ed91b594"
RESTORED, PAIRED, TWO = STUDIES = ("restored-paths", "support-forces", "two-bridges")
ROWS = 64
N = ROWS * len(p.SHIFTS)
BOARD = Path("reports/miss-questions.json")
FIT = "a0257e5d1542c9238f28079f2cd4071783e90d79377935f55405cb4e438fcdb4"
TOKENS = "045a37e43b1e129114b967bf5818f32331ae7c78bdabb07357d18980a3677c51"


def restored():
    pins = m.settings()["transfer_sources"]
    for name, pin in pins.items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Different repair ballot")
    prior = m.checked(r.PICKS, pins[str(r.PICKS)])
    older = m.checked(fs.p.RESULT, pins[str(fs.p.RESULT)])
    questions = m.checked(fs.p.QUESTIONS, older["questions"])
    catalog = m.checked(r.LIST, pins[str(r.LIST)])
    entries = r.read(r.RAW, pins[str(r.RAW)], r.BOUNDS[1], True)
    f = catalog["features"]
    if (
        prior["protocol"] != r.PIN
        or older["protocol"] != fs.p.PIN
        or prior["inventory"] != pins[str(r.LIST)]
        or older["inventory"] != prior["inventory"]
        or questions["inventory"] != prior["inventory"]
        or catalog["raw"] != pins[str(r.RAW)]
        or catalog["protocol"] != r.PIN
        or questions["protocol"] != fs.p.PIN
        or questions["features"] != f
        or fs.p.stamp(f) != fs.p.SOURCE
        or rf.select(prior["players"]) != set(prior["jobs"])
        or len(prior["jobs"]) != 12
    ):
        raise ValueError("Mismatched historical supports")
    first = prior["jobs"]
    second = fs.selection(questions["panels"]["test"], entries)
    eligible = {tuple(v["paths"]): v for v in entries if v["status"] == "eligible"}
    panels = {}
    for population, items in ((RESTORED, first), (PAIRED, second)):
        panels[population] = {}
        for k, job in items.items():
            rec = eligible[tuple(job["paths"])]
            if rec["carbon_sha256"] != job["carbon_sha256"] or k != rf.players.name(job["paths"]):
                raise ValueError("Unmatched spring measurements")
            panels[population][k] = case(job, r.MASS, f, rec["k_A2"])
    sources = {
        RESTORED: dict(protocol=r.PIN, choices=pins[str(r.PICKS)]),
        PAIRED: dict(protocol=fs.p.PIN, choices=older["choices"], questions=older["questions"]),
    }
    return f, panels, sources


def case(job, mass, features, k):
    estimates = bridges.force.estimates(features, dict(k_A2=k))
    angles = {tag: v["deflection_mdeg"] * 1070 / 1000 for tag, v in estimates.items()}
    return dict(
        paths=job["paths"],
        carbon_sha256=job["carbon_sha256"],
        fallback=k is None,
        inputs=p.features(mass, 1070, angles),
    )


def union(panels):
    if (
        set(panels) != set(STUDIES)
        or [len(panels[k]) for k in (RESTORED, PAIRED)] != [12, 16]
        or not 3 <= len(panels[TWO]) <= 30
    ):
        raise ValueError("Use the complete three ballots")
    by_carbon = {}
    for source in STUDIES:
        jobs = panels[source]
        if len({row["carbon_sha256"] for row in jobs.values()}) != len(jobs):
            raise ValueError("Repeated drawing on one ballot")
        for name, job in sorted(jobs.items()):
            key = job["carbon_sha256"]
            if (
                set(job) != {"inputs", "paths", "carbon_sha256", "fallback"}
                or len(key) != 64
                or any(c not in "0123456789abcdef" for c in key)
                or type(job["fallback"]) is not bool
                or len(job["paths"]) != (8 if source == TWO else 6)
            ):
                raise ValueError("Different carbon recipe")
            row = by_carbon.setdefault(
                key,
                dict(
                    name=key,
                    inputs=job["inputs"],
                    carbon_sha256=key,
                    fallback=job["fallback"],
                    membership={},
                ),
            )
            if row["inputs"] != job["inputs"] or job["fallback"] != row["fallback"]:
                raise ValueError("Incompatible spring inputs for shared drawing")
            row["membership"][source] = dict(name=name, paths=job["paths"])
    rows = [by_carbon[k] for k in sorted(by_carbon)]
    m.c.rules.readouts(rows)
    return rows


def panel(screen):
    if not screen:
        raise ValueError("Lock the complete spring panel first")
    f, panels, sources = restored()
    doc, other = bridges.screen.locked(screen)
    bridges.prepare(doc)
    if f != other or doc["repeats"] != 2:
        raise ValueError("Different parent gear or missing repeat")
    panels[TWO] = {
        name: case(job, bridges.b.MASSES[job["level"]], f, job["k_A2"])
        for name, job in doc["force_jobs"].items()
    }
    sources[TWO] = dict(protocol=bridges.b.PIN, choices=doc["picks"], screen=screen)
    return union(panels), sources


def deck(rows, old):
    """One model query per distinct input. Pad only with ungraded replay controls."""
    if not 1 <= len(rows) <= 58 or len(old) != p.TEST:
        raise ValueError("Invalid transfer size")
    seen = {}
    batch, indices, controls = [], [], []
    for case in rows:
        key = p.encode(case["inputs"])
        if key not in seen:
            seen[key] = len(batch)
            batch.append(dict(inputs=case["inputs"]))
        indices.append(seen[key])
    for j, r0 in enumerate(old):
        if len(batch) == ROWS:
            break
        key = p.encode(r0["inputs"])
        if key not in seen:
            controls.append(j)
            seen[key] = len(batch)
            batch.append(dict(inputs=r0["inputs"]))
    if (
        len(batch) != ROWS
        or len(controls) < 6
        or len(controls) + len(set(indices)) != ROWS
        or any("targets" in row for row in (*rows, *old))
    ):
        raise ValueError("Test labels or incomplete control batch")
    m.c.rules.readouts(batch)
    return batch, indices, controls


def inputs(screen):
    prior, schedules = m.locked(SCHEDULE)
    rows, sources = panel(screen)
    batch, indices, controls = deck(rows, prior["evaluation"])
    seen = set(schedules["carbon_sha256"])
    group = Counter(k for row in rows for k in row["membership"])
    return dict(
        screen=screen,
        schedule=SCHEDULE,
        sources=sources,
        cases=rows,
        index=indices,
        control=controls,
        ballots=dict(group),
        also_primary=[i for i, row in enumerate(rows) if row["carbon_sha256"] in seen],
    ), batch
