"""Verify the assignment of every balanced cut, force record and signed forecast."""

from __future__ import annotations

import json

import numpy as np

from . import balanced_cuts as m

rank, rule, c, p = m.rank, m.rule, m.c, m.p
joined = m.joined


def require(d, h):
    """Bind the tables to the two registered decisions and their source reports."""
    if (
        tuple(d) != tuple(m.PLANS)
        or tuple(h) != tuple(m.PLANS)
        or h["first"] != rule.PIN
        or h["rules"] != p.PIN
        or h["sweep"] != rank.PIN
        or h["recipe"] != m.recipe.PIN
    ):
        raise ValueError("Wrong rules or recipe")
    before = d["four-cuts"]
    plan = d["rankings"]
    fit = d["fit"]
    pred = d["predictions"]
    doc = d["forces"]
    grade = d["result"]
    rule.validate(d["first"])
    for study, keys in (
        ("rules", [*p.SOURCES, "panel", "rankings", "sweep"]),
        ("sweep", ["first", "panel", "choices"]),
    ):
        for k in keys:
            name = m.PLANS[k]
            path = "configs/" + name[6:] if name.startswith("rules-") else "reports/" + name
            if d[study]["sources"][path + ".json"] != h[k]:
                raise ValueError("Replaced source in " + study)
    if (
        before["reference"] != h["fixture"]
        or before["picks"] != h["choices"]
        or before["rules"] != rule.PIN
        or before["plan"] != h["panel"]
        or d["fixture"]["simulator"] != before["library"]
        or before["jobs"] != d["choices"]["jobs"]
        or plan["picks"] != h["choices"]
        or plan["plan"] != h["panel"]
        or plan["protocol"] != rank.PIN
        or plan["version"] != "all-cuts-ranks-1"
        or d["examples"]["protocol"] != p.PIN
        or d["prompts"]["board"] != h["examples"]
        or d["prompts"]["protocol"] != p.PIN
    ):
        raise ValueError("Different torque rig, nominations or prompts")
    if (
        fit["version"] != "sign-fit-1"
        or fit["steps"] != 924
        or fit["rows"] != 14784
        or fit["adapters"] != len(c.MODELS)
        or fit["plan"]["inputs"] != h["examples"]
        or fit["plan"]["prompts"] != h["prompts"]
        or fit["plan"]["protocol"] != p.PIN
        or fit["plan"]["roles"] != list(c.ROLES)
        or fit["plan"]["phases"] != list(p.STAGES)
        or pred["version"] != "sign-choices-1"
        or pred["scores"] != c.TOTAL
        or pred["job"]["plan"] != h["examples"]
        or pred["job"]["training"] != h["fit"]
        or pred["job"]["protocol"] != p.PIN
        or grade["reader"] != pred["reader"]
    ):
        raise ValueError("Different sign training run or readout order")
    if (
        doc["version"] != "all-cuts-1"
        or doc["protocol"] != rank.PIN
        or doc["ranks"] != h["rankings"]
        or doc["original"] != h["four-cuts"]
        or doc["catalog"] != h["panel"]
        or doc["nominations"] != h["choices"]
        or doc["library"] != before["library"]
        or grade["version"] != "eight-signs-results-1"
        or grade["protocol"] != p.PIN
        or grade["inputs"] != h["examples"]
        or grade["forces"] != h["forces"]
        or grade["predictions"] != h["predictions"]
    ):
        raise ValueError("Changed source for a graded result")


def board(d):
    plan = d["rankings"]
    ranks = rank.prepare(d["panel"], d["choices"])
    if any(p.encode(plan[k]) != p.encode(v) for k, v in ranks.items()):
        raise ValueError("Changed historical ranking")
    past = []
    positives = {}
    for key, n in zip(p.SOURCES, p.COUNTS, strict=True):
        rows = p.historical(key, d[key])
        if len(rows) != n:
            raise ValueError("Missing training example")
        past.extend(rows)
        positives[key] = sum(sum(r["targets"]) for r in rows)
    fresh = p.prospective(d["panel"], plan, d["four-cuts"])
    masses = {r["inputs"]["mass_mDa"] for r in fresh}
    if any(r["inputs"]["mass_mDa"] in masses and r["source"] != "four-cuts" for r in past):
        raise ValueError("Overlapping mass requires an explicit exclusion check")
    expected = dict(
        version="sign-archive-1",
        protocol=p.PIN,
        reader=d["examples"]["reader"],
        labels=list(p.LABELS),
        positives=positives,
        training=past,
        evaluation=fresh,
    )
    if p.encode(expected) != p.encode(d["examples"]):
        raise ValueError("Changed training wheel, grouping or input")
    return expected


def trial_rows(raw):
    for name, row in sorted(raw.items()):
        n = sum(q["record"] is not None for *_, q in joined.st.sequence("service", row))
        yield dict(gear=name, saved=n, record_json=p.encode(row).decode())


def trials(d, h, part, raw):
    if part not in m.PARTS:
        raise ValueError("Unknown force experiment")
    known = part == "nominated"
    expected = {k: row for k, row in d["rankings"]["jobs"].items() if row["nominated"] is known}
    if set(expected) != set(raw) or len(raw) != m.PARTS[part]:
        raise ValueError("Incomplete or reassigned force experiment")
    panel = d["panel"]
    selected = {
        rank.name(group, row["paths"]): row
        for group, rows in panel["drawings"].items()
        for row in rows
        if row["status"] == "eligible"
    }
    fixture = d["fixture"]
    results = {}
    for k, job in expected.items():
        row = raw[k]
        if (
            row["name"] != k
            or row["level"] != "middle"
            or row["plan"] != h["choices" if known else "rankings"]
        ):
            raise ValueError("Different measurement or torque")
        proposal = selected[k]
        mass = rule.GROUPS[job["group"]][-1]
        if proposal["k_A2"] is None or job["carbon_sha256"] != proposal["carbon_sha256"]:
            raise ValueError("Changed spring prediction")
        profile = dict(estimates=rank.score.estimates(panel["features"], proposal))
        measured = m.force.evaluate(row, rule.TORQUE, profile, fixture["fields"], fixture["limits"])
        results[k] = dict(**measured, mass_mDa=mass, fallback=False)
    states = sum(x["saved"] for x in trial_rows(raw))
    doc = d["four-cuts" if known else "forces"]
    if (
        states != doc["states"]
        or states != doc["repeated"]
        or p.encode(results) != p.encode({k: doc["results"][k] for k in expected})
    ):
        raise ValueError("Different signed measurements or state counts")
    if known and (
        set(doc["results"]) != set(expected)
        or any(doc["drawings"][k]["follower"] != d["recipe"]["references"][k] for k in expected)
        or rank.score.grade(doc["jobs"], doc["drawings"], results) != doc["decision"]
    ):
        raise ValueError("Changed first competition")
    return results


def sweep(d, scores):
    old, new = scores["nominated"], scores["fresh"]
    doc = d["forces"]
    results = {**old, **new}
    graded = rank.grade(d["rankings"], results)
    if (
        set(old) & set(new)
        or sorted(old) != doc["reused"]
        or sorted(new) != doc["new"]
        or doc["prior_states"] != d["four-cuts"]["states"]
        or p.encode(results) != p.encode(doc["results"])
        or p.encode(graded) != p.encode(doc["decision"])
    ):
        raise ValueError("Changed budget comparison")
    return graded


def assess(d, examples, raw):
    """Regenerate unrounded probabilities and evaluate each of the 196 wheels once."""
    pred = d["predictions"]
    c.validate_runs(pred["job"], pred["runs"], raw, d["prompts"])
    if p.encode(c.summary(examples, raw)) != p.encode(pred["decisions"]):
        raise ValueError("Changed signed forecast")
    y, peak = [], []
    doc = d["forces"]
    cases = examples["evaluation"]
    if [r["name"] for r in cases] != doc["new"]:
        raise ValueError("Unexpected evaluation roster")
    for x in cases:
        body = doc["results"][x["name"]]
        axes = body["directions"]
        angles = {k: v["estimate_mdeg"] for k, v in axes.items()}
        if p.features(body["mass_mDa"], body["nominal_pN_nm"], angles) != x["inputs"] or any(
            v["load"] != (rule.TORQUE if k[-1] == "+" else -rule.TORQUE) for k, v in axes.items()
        ):
            raise ValueError("Different mass, torque or spring estimate")
        y.append(p.outcome(body))
        peak.append(max(angles.values()))
    scores = m.metrics.evaluate(examples, raw, np.asarray(y, dtype=np.int8), np.asarray(peak))
    if p.encode(scores) != p.encode(d["result"]["decision"]):
        raise ValueError("Changed sign grade")
    return scores


def compare(db, name, part, items):
    for row, want in zip(joined.rows(db, name, part), items, strict=True):
        if p.encode(row) != p.encode(want):
            raise ValueError("Changed " + name + " row in " + part)


def run(db):
    d, h = joined.documents(db, m.PLANS)
    require(d, h)
    examples = board(d)
    lab = m.geometry(db)
    plan = d["rankings"]
    compare(db, "drawings", "geometry", m.drawings(d["panel"], plan["jobs"], lab))
    compare(db, "rankings", "geometry", m.rankings(plan))
    compare(db, "training", "train", m.training(examples))
    compare(db, "inputs", "test", m.inputs(examples))
    for role in m.ROLES:
        compare(db, "questions", role, m.questions(role, examples))
    raw = m.recover(db)
    for role, items in m.decisions(examples, raw):
        compare(db, "decisions", role, items)
    scores = {}
    for part in m.PARTS:
        rows = list(joined.rows(db, "trials", part))
        records = {r["gear"]: json.loads(r["record_json"]) for r in rows}
        if rows != list(trial_rows(records)):
            raise ValueError("Changed trial order or record")
        scores[part] = trials(d, h, part, records)
        compare(db, "loads", part, m.loads(scores[part]))
    a = sweep(d, scores)
    b = assess(d, examples, raw)
    return dict(
        references=lab.verify(),
        wheels=a["wheels"],
        tests=a["signed_loads"],
        nominated=len(scores["nominated"]),
        fresh=len(scores["fresh"]),
        states=d["forces"]["states"] + d["forces"]["prior_states"],
        primary=a["primary"],
        lightest=a["lightest"],
        scores=c.TOTAL,
        forecasts=len(b["players"]),
        inspectors=len(d["predictions"]["decisions"]["inspection"]),
        difference=b["primary"],
    )
