"""Recompute every two-bridge ranking, ballot and verdict from portable tables."""

from __future__ import annotations

import hashlib
import json

from . import bridge_drawings as m
from . import cut_replay as base

joined = m.joined
b, s, g, t = m.b, m.s, m.game, m.readout
screen, final = m.screen, m.final


def require(d, h):
    if tuple(d) != tuple(m.PLANS) or tuple(h) != tuple(m.PLANS):
        raise ValueError("Missing Bridge Search plans")
    pairs, old, study, words = d["pairs"], d["library"], d["study"], d["tokens"]
    fit, scores, picks, grade, forces = d["fit"], d["logits"], d["picks"], d["graded"], d["forces"]
    if (
        h["rules"] != b.PIN
        or h["play"] != g.PIN
        or h["recipe"] != m.recipe.PIN
        or pairs["protocol"] != b.PIN
        or pairs["version"] != "bridge-interactions-1"
        or pairs["scale"] != b.SCALE
        or b.stamp(pairs["features"]) != b.SOURCE
        or old["protocol"] != b.rf.PIN
        or old["features"] != pairs["features"]
        or study["protocol"] != g.PIN
        or study["version"] != "bridge-game-1"
        or study["training"] != h["library"]
        or study["interactions"] != h["pairs"]
        or words["protocol"] != g.PIN
        or words["version"] != "bridge-tokens-1"
        or words["interactions"] != h["pairs"]
        or words["markers"] != study["markers"]
    ):
        raise ValueError("Different parent, pair study or training set")
    plan = fit["plan"]
    steps = len(g.STAGES) * len(g.SEEDS) * g.EPOCHS
    if (
        fit["version"] != "bridge-fit-1"
        or plan["protocol"] != g.PIN
        or plan["inputs"] != h["study"]
        or plan["prompts"] != h["tokens"]
        or plan["interactions"] != h["pairs"]
        or plan["contexts"] != g.CONTEXTS
        or plan["active"] != g.ACTIVE
        or plan["roles"] != list(g.ROLES)
        or plan["phases"] != list(g.STAGES)
        or plan["metrics"] != list(g.LOSS)
        or fit["adapters"] != len(t.MODELS)
        or fit["updates"] != steps
        or fit["groups"] != steps * study["groups"]
        or fit["examples"] != 4 * fit["groups"]
        or not 0 <= fit["error"] <= 1e-9
        or not 0 <= fit["gradient_error"] <= 2e-9
        or words["groups"] != {k: v["plan"] for k, v in fit["run"]["parts"].items()}
        or scores["version"] != "bridge-players-1"
        or scores["scores"] != t.SCORES
        or scores["job"]["protocol"] != g.PIN
        or scores["job"]["training"] != h["fit"]
        or scores["job"]["study"] != h["study"]
    ):
        raise ValueError("Different fit or score receipt")
    levels = {str(k) for k in m.LEVELS}
    if (
        picks["version"] != "bridge-choices-1"
        or picks["protocol"] != g.PIN
        or picks["players"] != h["logits"]
        or picks["study"] != h["study"]
        or picks["methods"] != list(s.METHODS)
        or picks["challengers"] != list(s.CHALLENGE)
        or picks["axes"] != list(b.AXES)
        or picks["shortlist"] != s.KEEP
        or picks["sample"] != s.DRAW
        or picks["programs"] != sum(b.SIZES.values())
        or set(picks["by_carbon"]) != levels
        or grade["version"] != "bridge-screen-1"
        or grade["picks"] != h["picks"]
        or grade["protocol"] != g.PIN
        or grade["total"] != picks["to_solve"]
        or grade["repeats"] != 2
        or set(grade["by_carbon"]) != levels
        or forces["version"] != "two-bridges-1"
        or forces["protocol"] != b.PIN
        or forces["screen"] != h["graded"]
        or forces["choices"] != h["picks"]
        or forces["jobs"] != grade["force_jobs"]
        or forces["library"] != d["rules"]["engine"]
        or forces["library"] != d["fixture"]["simulator"]
        or forces["nominal_pN_nm"] != b.rf.cut.TORQUE
    ):
        raise ValueError("Changed ranking, spring ballot or force trial")


def history(d, rows):
    pairs = d["pairs"]
    f = pairs["features"]
    coef, missing = b.expansion(f, pairs["inputs"])
    if (
        coef != pairs["terms"]
        or missing != pairs["missing_terms"]
        or len(rows) != b.rf.COUNT
        or b.rf.summary(f, rows) != d["library"]["summary"]
    ):
        raise ValueError("Changed measurements or training population")
    train = g.lessons(pairs, rows)
    study = d["study"]
    if (
        len(train) != study["eligible"]
        or len(train) != d["fit"]["plan"]["examples"]
        or len(train) // 4 != study["groups"]
        or len(train) % 4 != study["omitted_per_step"]
        or b.stamp(g.markers(f)) != study["markers"]
        or b.stamp(m.prompts(pairs)) != d["tokens"]["prompts"]
        or study["records"]
        != dict(
            pairs=g.pack(train.terms, "<i4"),
            prior=g.pack(train.prior, "<i8"),
            margin=g.pack(train.margin, "<i8"),
        )
    ):
        raise ValueError("Changed pair contributions, training margins or prompts")
    return train


def inventory(db, catalog):
    for level in m.LEVELS:
        marker = hashlib.sha256()
        for codes in m.programs(db, level):
            codes[:, 6:] += b.SPLIT
            marker.update(codes.tobytes())
        if catalog[str(level)] != dict(
            count=b.SIZES[level], cut_patterns=b.LAYOUTS[level], sha256=marker.hexdigest()
        ):
            raise ValueError("Changed program order or membership")


def geometry(lab):
    def inspect(level, i, paths):
        name = screen.identifier(level, i)
        row = lab.checked.get(name)
        if row is None or paths != row["paths"]:
            raise ValueError("Unknown geometry query")
        if row["status"] == "eligible":
            lab.removed(name)
        return {
            k: row[k] for k in ("status", "carbon_sha256", "caps", "drift_A") if row[k] is not None
        }

    return inspect


def rerank(d, train, raw, lab, coef):
    scores = d["logits"]
    joined_scores = t.validate_runs(scores["job"], scores["runs"], raw, d["fit"], d["tokens"])
    model = s.model(d["pairs"], train, joined_scores, coef)
    choices = {}
    inspect = geometry(lab)
    for level in m.LEVELS:
        key = str(level)
        report, claims = s.search(level, model, inspect, s.RECHECK, d["pairs"]["catalog"][key])
        if b.encode(report) != b.encode(d["picks"]["by_carbon"][key]):
            raise ValueError("Changed ranking or search cost")
        choices[key] = claims
    guesses = dict(by_carbon=choices, coefficients=model.ridge.tolist())
    if b.stamp(guesses) != d["picks"]["claims"]:
        raise ValueError("Different complete rankings")
    return guesses


def selection(d, claims, rows):
    f = d["pairs"]["features"]
    doc = d["graded"]
    tasks = screen.tasks(claims, f)
    truth = {k: {} for k in m.LEVELS}
    jobs = {}
    for job, row in zip(tasks, rows, strict=True):
        if b.encode(screen.record(f, job, row["k_A2"])) != b.encode(row):
            raise ValueError("Different simultaneous solve, margin or assignment")
        truth[job["level"]][job["index"]] = row
        name = job["name"]
        if name in doc["force_jobs"]:
            jobs[name] = dict(job, k_A2=row["k_A2"], margin=row["margin"])
    grades = {
        str(k): screen.level_grade(k, claims["by_carbon"][str(k)], truth[k]) for k in m.LEVELS
    }
    final.prepare(doc)
    if (
        len(tasks) != doc["total"]
        or b.encode(grades) != b.encode(doc["by_carbon"])
        or sum(v["unresolved"] for v in grades.values()) != doc["unresolved"]
        or b.encode(jobs) != b.encode(doc["force_jobs"])
    ):
        raise ValueError("Changed spring decisions or force assignments")


def trials(d, h, raw, lab):
    doc = d["forces"]
    jobs = doc["jobs"]
    if set(jobs) != set(raw) or set(jobs) != set(doc["drawings"]):
        raise ValueError("Missing force trial")
    results = {}
    fixture = d["fixture"]
    for name, job in jobs.items():
        v = raw[name]
        record = doc["drawings"][name]
        driver, child = lab.build(name)
        if (
            v["name"] != name
            or v["plan"] != h["graded"]
            or v["level"] != "middle"
            or record["follower"] != child.signature()
            or record["driver"] != driver.signature()
            or record["removed"] != lab.removed(name)
            or record["paths"] != job["paths"]
            or record["carbon_sha256"] != job["carbon_sha256"]
            or record["caps"] != job["caps"]
            or record["center_change_A"] != job["drift_A"]
            or record["saving"] != job["level"]
            or record["mass_mDa"] != b.MASSES[job["level"]]
        ):
            raise ValueError("Different gear, mass or orientation")
        profile = dict(estimates=final.force.estimates(d["pairs"]["features"], job))
        values = b.rf.cut.service.evaluate(
            v, b.rf.cut.TORQUE, profile, fixture["fields"], fixture["limits"]
        )
        results[name] = dict(**values, mass_mDa=record["mass_mDa"], fallback=job["k_A2"] is None)
    outcome = final.grade(d["graded"], doc["drawings"], results)
    states = sum(v["saved"] for v in base.trial_rows(raw))
    if (
        states != doc["states"]
        or states != doc["repeated"]
        or b.encode(results) != b.encode(doc["results"])
        or b.encode(outcome) != b.encode(doc["decision"])
    ):
        raise ValueError("Changed load, return, or decision")
    return results


def dimensions(d):
    return m.sizes(
        sum(v["geometry_checked"] for v in d["picks"]["by_carbon"].values()),
        d["graded"]["total"],
        len(d["graded"]["force_jobs"]),
    )


def overview(d):
    x = d["forces"]["decision"]
    return dict(
        programs=sum(b.SIZES.values()),
        interactions=b.COUNT,
        training=d["study"]["eligible"],
        scores=t.SCORES,
        methods=len(s.METHODS),
        solves=d["graded"]["total"],
        unresolved=d["graded"]["unresolved"],
        forces=x["distinct"],
        directions=x["directions"],
        valid=x["valid"],
        passes=x["passes"],
        primary=x["primary"],
        minimum_mDa=x["minimum_mDa"],
    )


def run(db):
    d, h = joined.documents(db, m.PLANS)
    require(d, h)
    if dimensions(d) != db.counts:
        raise ValueError("Changed table sizes")
    pairs = d["pairs"]
    f = pairs["features"]
    inventory(db, pairs["catalog"])
    lab = m.library(db)
    base.compare(db, "paths", "geometry", m.earlier.paths(f))
    base.compare(db, "interactions", "basis", m.interactions(pairs))
    base.compare(db, "questions", "pairs", m.question_rows(pairs))
    bank = history(d, m.restore(db))
    raw = m.recover(db)
    coef = [row["ridge"] for row in joined.rows(db, "coefficients", "train")]
    claims = rerank(d, bank, raw, lab, coef)
    for name, part, items in [
        ("coefficients", "train", m.coefficients(claims)),
        ("inspections", "geometry", m.inspect_rows(f, claims)),
        ("nominations", "test", m.nominations(claims)),
        ("forecasts", "test", m.forecasts(claims)),
    ]:
        base.compare(db, name, part, items)
    selection(d, claims, list(joined.rows(db, "springs", "test")))
    items = list(joined.rows(db, "trials", "test"))
    records = {v["gear"]: json.loads(v["record_json"]) for v in items}
    if list(base.trial_rows(records)) != items:
        raise ValueError("Reordered or repeated force trial")
    results = trials(d, h, records, lab)
    base.compare(db, "loads", "test", base.m.loads(results))
    return overview(d)
