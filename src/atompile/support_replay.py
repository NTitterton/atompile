"""Verify support restoration, frozen readouts and signed loads from AtomPile alone."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from . import cut_replay as base
from . import support_repairs as m

p, r, g, rank = m.p, m.r, m.g, m.rank
joined = m.joined


def require(d, h):
    if tuple(d) != tuple(m.PLANS) or tuple(h) != tuple(m.PLANS):
        raise ValueError("Missing Support Repairs plans")
    q, t, pred = d["questions"], d["examples"], d["picks"]
    train = d["fit"]
    fit = train["plan"]
    role = d["submissions"]
    signed = d["comparison"]
    label = d["result"]
    body = d["forces"]
    prompts = d["prompts"]
    if (
        h["rules"] != p.PIN
        or h["roster"] != r.PIN
        or h["recipe"] != m.recipe.PIN
        or d["roster"]["sources"]["reports/four-cuts-list.json"] != h["original"]
        or d["roster"]["sources"]["reports/four-cuts-choices.json"] != h["earlier"]
        or d["fixture"]["simulator"] != d["roster"]["engine"]
        or d["library"]["protocol"] != r.PIN
        or p.stamp(d["library"]["features"]) != p.SOURCE
        or role["protocol"] != r.PIN
        or role["inventory"] != h["library"]
        or role["adapter"] != r.cut.MODEL
        or signed["library"] != d["fixture"]["simulator"]
        or signed["choices"] != h["submissions"]
        or signed["jobs"] != role["jobs"]
        or signed["inventory"] != h["library"]
        or signed["protocol"] != r.PIN
    ):
        raise ValueError("Changed parent, fixture or restoration experiment")
    if (
        q["version"] != "support-questions-1"
        or q["protocol"] != p.PIN
        or q["inventory"] != h["library"]
        or q["features"] != d["library"]["features"]
        or q["axes"] != list(p.AXES)
        or t["protocol"] != p.PIN
        or t["questions"] != h["questions"]
        or prompts["protocol"] != p.PIN
        or prompts["questions"] != h["questions"]
        or prompts["training"] != h["examples"]
    ):
        raise ValueError("Wrong repair menus")
    n = 4 * len(q["panels"]["train"])
    if (
        fit["protocol"] != p.PIN
        or fit["inputs"] != h["questions"]
        or fit["training"] != h["examples"]
        or fit["prompts"] != h["prompts"]
        or fit["roles"] != list(g.ROLES)
        or fit["phases"] != list(p.STAGES)
        or fit["metrics"] != list(g.game.LOSS)
        or train["adapters"] != len(g.MODELS)
        or train["version"] != "support-fit-1"
        or train["rows"] != 36 * n
        or train["steps"] != 36 * n // p.BATCH
        or fit["contexts"] != n
        or fit["examples"] * 4 != n
        or not 0 <= train["gradient_error"] <= 2e-9
        or not 0 <= train["error"] <= 2e-10
        or prompts["groups"]["train"] != {k: v["plan"] for k, v in train["run"]["parts"].items()}
    ):
        raise ValueError("Wrong trained player set")
    if (
        pred["version"] != "support-choices-1"
        or pred["job"]["training"] != h["fit"]
        or pred["job"]["protocol"] != p.PIN
        or pred["job"]["plan"] != h["questions"]
        or pred["job"]["counts"] != list(g.sizes(len(q["panels"]["test"])))
        or pred["scores"] != g.total(q["panels"])
        or label["protocol"] != p.PIN
        or label["choices"] != h["picks"]
        or label["questions"] != h["questions"]
        or label["inventory"] != h["library"]
        or body["protocol"] != p.PIN
        or body["questions"] != h["questions"]
        or body["choices"] != h["picks"]
        or body["reference"]["library"] != d["fixture"]["simulator"]
    ):
        raise ValueError("Different assignments or scores")


def overview(d):
    """Use the same size and identity checks for the repository index and table consumers."""
    library = d["library"]["summary"]
    test = d["result"]
    forces = d["forces"]
    comparison = d["comparison"]
    search = set(comparison["jobs"])
    direct = set(forces["jobs"])
    return dict(
        programs=library["geometries"],
        eligible=library["outcomes"]["eligible"],
        training=len(d["questions"]["panels"]["train"]),
        test=len(d["questions"]["panels"]["test"]),
        scores=d["picks"]["scores"],
        designers=len(g.DESIGN),
        challengers=len(g.CHALLENGE),
        improvement_mdeg=test["primary"]["mean_mdeg"],
        signed=8 * (len(search) + len(direct)),
        unique=len(search | direct),
        states=comparison["states"] + forces["states"],
        search_pass=bool(comparison["decision"]["primary"]),
        repair_pass=forces["decision"]["totals"]["all_eight"],
    )


def board(d, rows):
    f = d["library"]["features"]
    if r.summary(f, rows) != d["library"]["summary"]:
        raise ValueError("Changed spring estimates")
    cases, counts = p.project(f, rows)
    q = d["questions"]
    if cases != q["panels"] or counts != q["counts"]:
        raise ValueError("Different physical layouts or pairing")
    for key, ref in [("train", d["examples"]["training"]), ("test", d["result"]["targets"])]:
        if p.labels(rows, cases[key], f, key) != ref:
            raise ValueError("Different target margins or menu order")
    missing = {
        tuple(row["paths"])
        for row in rows
        if row.get("k_A2") is None and row["status"] == "eligible"
    }
    if [
        dict(id=z["id"], repair=i)
        for z in cases["test"]
        for i in z["menu"]
        if (*z["removed"], i) in missing
    ] != d["result"]["missing"]:
        raise ValueError("Changed missing labels")
    return dict(**cases, labels=d["examples"]["training"])


def search(d, rows):
    draft = d["submissions"]
    f = d["library"]["features"]
    prior, earlier = d["original"]["features"], d["earlier"]
    received = draft["record"]
    ids = rank.alignment(f, received["prompt"], prior, earlier)
    z = rank.decode(received["raw"]["logits"], ids, earlier)
    points = rank.scores(f, z)
    choices, jobs = rank.shortlist(d["roster"], rows, points)
    if (
        received["features"] != p.SOURCE
        or {k: v.tolist() for k, v in points.items()} != draft["scores"]
        or choices != draft["players"]
        or jobs != draft["jobs"]
    ):
        raise ValueError("Different restoration order")
    return jobs


def votes(board, raw, penalty):
    """Recompute the engineering controls and joined player policies without the checkout."""
    train, test = board["train"], board["test"]
    g.game.lessons(train, board["labels"])
    labels = np.asarray([v["margins"] for v in board["labels"]], np.int64)
    mode = int(np.bincount(labels.argmin(-1).ravel(), minlength=4).argmax())
    ridge = g.ridge(train, labels, test, penalty)
    a = {
        "gain": g.choices(test, g.game.inputs(test)),
        "train-mean": g.relative(train, labels, test),
        "ridge": g.choices(test, ridge.min(-1)),
    }
    c = {"mode": [[mode] * 4 for _ in test], "ridge": g.axes(-ridge)}
    for k, x, y in g.probabilities(test, raw):
        a[k] = g.choices(test, x)
        c[k] = g.axes(y)
    return dict(order=[q["id"] for q in test], restoration=a, diameter=c)


def assess(d, study, raw):
    pred = d["picks"]
    g.validate_runs(pred["job"], pred["runs"], raw, d["prompts"])
    decisions = votes(study, raw, d["rules"]["ridge"])
    if decisions != pred["decisions"]:
        raise ValueError("Changed repair decisions")
    result = d["result"]
    grade = m.result.grade(study["test"], result["targets"], decisions, d["rules"])
    if p.encode(grade) != p.encode({k: result[k] for k in grade}):
        raise ValueError("Different repair or challenge scores")
    return decisions


def dimensions(rows, board, search_jobs):
    counts = Counter(p.part(r["paths"][:5]) for r in rows if r["status"] == "eligible")
    return m.sizes(
        len(board["train"]), len(board["test"]), counts["train"], counts["test"], len(search_jobs)
    )


def workshop(stock, features, rows):
    proposals = {
        rank.name(z["paths"]): (tuple(z["paths"]), z["carbon_sha256"])
        for z in rows
        if z["status"] == "eligible"
    }
    return m.Workshop(stock, features, proposals)


def trials(d, h, part, raw, rows, lab):
    if part not in m.FORCE:
        raise ValueError("Unknown study")
    repair = part == "repair"
    expected = d["forces" if repair else "comparison"]
    roster = d["submissions"]
    test = d["questions"]["panels"]["test"]
    jobs = m.panel.selection(test, rows) if repair else roster["jobs"]
    f = d["library"]["features"]
    lookup = {rank.name(v["paths"]): v for v in rows if v["status"] == "eligible"}
    if (
        set(jobs) != set(raw)
        or jobs != expected["jobs"]
        or set(jobs) != set(expected["drawings"])
        or expected["nominal_pN_nm"] != r.cut.TORQUE
    ):
        raise ValueError("Different force trials")
    fixture = d["fixture"]
    results = {}
    for k, job in jobs.items():
        row = raw[k]
        shape = expected["drawings"][k]
        driver, child = lab.build(k)
        proposal = lookup[k]
        if (
            row["name"] != k
            or row["level"] != "middle"
            or row["plan"] != h["picks" if repair else "submissions"]
            or job["paths"] != proposal["paths"]
            or shape["paths"] != proposal["paths"]
            or shape["follower"] != child.signature()
            or shape["driver"] != driver.signature()
            or shape["removed"] != r.sites(lab.stock.base, f, proposal["paths"])
            or shape["caps"] != proposal["caps"]
            or shape["center_change_A"] != proposal["drift_A"]
        ):
            raise ValueError("Reassigned force test or changed atoms")
        profile = dict(estimates=m.panel.run.earlier.estimates(f, proposal))
        measured = r.cut.service.evaluate(
            row, r.cut.TORQUE, profile, fixture["fields"], fixture["limits"]
        )
        results[k] = dict(**measured, mass_mDa=r.MASS, fallback=proposal["k_A2"] is None)
    n = sum(z["saved"] for z in base.trial_rows(raw))
    if (
        n != expected["states"]
        or n != expected["repeated"]
        or p.encode(results) != p.encode(expected["results"])
    ):
        raise ValueError("Different forces or counts")
    decision = (
        m.panel.grade(test, d["picks"]["decisions"], jobs, expected["drawings"], results)
        if repair
        else m.panel.run.grade(roster, expected["drawings"], results)
    )
    if p.encode(decision) != p.encode(expected["decision"]):
        raise ValueError("Different decision under load")
    return results


def run(db):
    d, h = joined.documents(db, m.PLANS)
    require(d, h)
    lab = m.library(db)
    f = d["library"]["features"]
    base.compare(db, "paths", "geometry", m.paths(f))
    rows = m.restore(db, f)
    examples = board(d, rows)
    jobs = search(d, rows)
    if dimensions(rows, examples, jobs) != db.counts:
        raise ValueError("Changed dimensions")
    base.compare(db, "nominations", "search", m.nominations(d["submissions"]))
    for split, answers in [("train", examples["labels"]), ("test", d["result"]["targets"])]:
        base.compare(db, "inputs", split, m.menus(examples[split]))
        base.compare(db, "targets", split, answers)
    for role in m.TRACKS:
        base.compare(db, "questions", role, m.questions(role, examples["test"]))
    raw = m.recover(db, len(examples["test"]))
    choice = assess(d, examples, raw)
    for role, answers in m.decisions(choice):
        base.compare(db, "decisions", role, answers)
    for part in m.FORCE:
        items = list(joined.rows(db, "trials", part))
        runs = {x["gear"]: json.loads(x["record_json"]) for x in items}
        if list(base.trial_rows(runs)) != items:
            raise ValueError("Different order or repeated trial")
        results = trials(d, h, part, runs, rows, lab)
        base.compare(db, "loads", part, base.m.loads(results))
    return overview(d)
