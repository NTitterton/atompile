"""Recompute the three searches, six choices per mass, force grades and drive credits."""

from __future__ import annotations

import hashlib
import json
from itertools import islice

import numpy as np

from . import second_drive as motion
from . import second_gears as m
from . import split_replay as original

s, e, joined = m.s, m.e, m.joined
base, drive = original.base, original.drive
compare = base.compare


def require(d, h):
    if tuple(d) != tuple(m.PLANS) or tuple(h) != tuple(m.PLANS):
        raise ValueError("Missing second split plans")
    cfg = d["rules"]
    sources = {k: h[k] for k in ("menus", "search")} | dict(
        training=m.contest.q.FIT, schedules=m.contest.q.SCHEDULE
    )
    vote = d["votes"]
    prompt = d["questions"]
    measured = d["forces"]
    run = d["drive"]
    if (
        h["rules"] != s.PIN
        or h["protocol"] != s.drive.PIN
        or h["source"] != e.PIN
        or h["recipe"] != m.recipe.PIN
        or h["parents"] != cfg["sources"]["reports/split-paths.json"]
        or h["earlier"] != cfg["sources"]["reports/split-drive.json"]
        or h["wheels"] != d["source"]["sources"]["reports/four-cuts-list.json"]
        or h["library"] != d["source"]["sources"]["reports/restored-paths-list.json"]
        or h["menus"] != d["search"]["menus"]
        or any(
            d[k]["protocol"] != s.PIN
            for k in ("menus", "search", "questions", "votes", "forces", "drive")
        )
        or prompt["panel"]["search"] != h["search"]
        or prompt["panel"]["sources"] != sources
        or prompt["reader"] != vote["reader"]
        or vote["sources"] != sources
        or vote["questions"] != h["questions"]
        or vote["controls"] != h["controls"]
        or d["controls"]["questions"] != h["questions"]
        or d["controls"]["study"] != "second"
        or measured["search"] != h["search"]
        or measured["plan"] != h["questions"]
        or measured["menus"] != h["menus"]
        or measured["controls"] != h["controls"]
        or measured["picks"] != h["votes"]
        or measured["tickets"] != vote["tickets"]
        or run["source"] != h["forces"]
        or run["reference"] != h["earlier"]
        or run["search"] != h["search"]
        or run["picks"] != h["votes"]
    ):
        raise ValueError("Different source or measurement")


def reconstruct(db):
    """Rejoin all visits, preserving order within and across generations."""
    data = {s.key(*key): [] for key in m.BRANCHES}
    items = iter(
        zip(joined.rows(db, "edits", "geometry"), joined.rows(db, "springs", "search"), strict=True)
    )
    for stage in joined.rows(db, "stages", "search"):
        root, n, g, count = (stage[k] for k in ("root", "loss", "generation", "count"))
        branch = data[s.key(root, n)]
        if (
            g != len(branch)
            or type(count) is not int
            or not 0 <= count <= (s.COUNT if g else m.INITIAL[n])
        ):
            raise ValueError("Changed stage")
        block = dict(round=g, menus=json.loads(stage["menus_json"]), rows=[])
        branch.append(block)
        for i in range(count):
            pair = next(items, None)
            if pair is None:
                raise ValueError("Missing spring or geometry")
            edit, score = pair
            if (
                any(tuple(row[k] for k in m.KEY) != (root, n, g, i) for row in pair)
                or edit["carbon_sha256"] != score["carbon_sha256"]
            ):
                raise ValueError("Reassigned response")
            extra = {k: score[k] for k in ("stream", "lower", "rank", "estimate")}
            if not g and any(v is not None for v in extra.values()):
                raise ValueError("Unexpected first-step field")
            margin = score["margin"]
            block["rows"].append(
                dict(
                    **s.identity(edit),
                    margin=margin,
                    ancestor=score["ancestor"],
                    k_A2=score["k_A2"],
                    **(extra if g else {}),
                )
            )
    if next(items, None) is not None:
        raise ValueError("Extra spring or geometry")
    compare(db, "stages", "search", m.stages(data))
    compare(db, "edits", "geometry", m.edits(data))
    compare(db, "springs", "search", m.springs(data))
    return data


def calibration(d):
    prior = d["parents"]
    anchor = prior["results"][s.START]
    if (
        anchor["successes"] != 8
        or prior["decision"]["selected"] != s.START
        or not d["earlier"]["success"]
    ):
        raise ValueError("Unqualified starting wheel")
    return dict(
        k_A2=prior["jobs"][s.START]["k_A2"],
        angles_mdeg={tag: anchor["directions"][tag]["along_mdeg"] for tag in e.TAGS},
    )


def nominees(d):
    vote = d["votes"]
    return dict(tickets=vote["tickets"], jobs={k: d["search"]["jobs"][k] for k in vote["jobs"]})


def ballots(plan, pin, vote, controls):
    """Recover each player's forecast from the saved digit scores at all four rotations."""
    t = m.contest.t
    c, p = t.c, t.p
    rows = plan["panel"]["cases"]
    take = plan["panel"]["index"]
    new = len(set(take))
    width = 2 * p.COLS
    nview = len(p.SHIFTS)
    measured = t.unpack(vote["readouts"])
    mixed = t.unpack(controls["mixed"])
    if (
        vote["questions"] != pin
        or controls["questions"] != pin
        or list(p.SHIFTS) != plan["shifts"]
        or list(p.LABELS) != vote["forecasts"]["signs"]
        or vote["forecasts"]["names"] != [x["name"] for x in rows]
        or len(rows) != len(take)
        or set(take) != set(range(new))
        or controls["controls"] != plan["panel"]["control"]
        or controls["retained"] != new * nview * width * len(measured)
        or vote["scores"] != t.TOTAL
        or vote["scores"] - vote["checked"] != controls["retained"]
        or len(vote["runs"]) != 2
    ):
        raise ValueError("Different query order or width")
    for i, run in enumerate(vote["runs"]):
        t.inspect(run, pin, plan, bool(i), vote["readouts"])
        if run["groups"]["mixed"] != t.stamp(controls["mixed"]):
            raise ValueError("Different mixed scores")
    raw = {}
    for name, a in measured.items():
        limit = new * nview
        if a[:limit].tobytes() != mixed[name][:limit].tobytes():
            raise ValueError("Unconfirmed model output")
        raw[name] = a.reshape(-1, nview, width)[take].reshape(-1, width)
    z = np.tile(raw["base"], (1, 2))
    values = {"base": c.rules.bernoulli(c.game.split(z)[0])}
    probabilities = vote["forecasts"]["probabilities"]
    positions = c.rules.views(rows)
    for stage in p.STAGES:
        for seed in p.SEEDS:
            key = f"{stage}-{seed}"
            pair = np.concatenate([raw[r + "-" + key] for r in c.ROLES], axis=1)
            prediction, _ = c.game.policies(pair, z, positions)
            values[key] = c.rules.bernoulli(prediction)
        values[stage] = np.mean([values[f"{stage}-{k}"] for k in p.SEEDS], axis=0)
    for key, a in values.items():
        expected = c.rules.physical(a).mean(axis=1).round(11).tolist()
        if expected != probabilities[key]:
            raise ValueError("Signed forecast differs from raw scores")


def election(d):
    panel = d["questions"]["panel"]
    rows, groups, initial = m.contest.competitors(d["search"])
    if rows != panel["cases"] or groups != panel["groups"] or initial != panel["initial"]:
        raise ValueError("Changed ballot questions")
    seen = {}
    for job, j in zip(rows, panel["index"], strict=True):
        if seen.setdefault(s.encode(job["inputs"]), len(seen)) != j:
            raise ValueError("Changed shared input")
    votes = d["votes"]
    result = m.contest.nominations(panel, votes["forecasts"])
    if (
        votes["unique"] != len(seen)
        or votes["cases"] != len(rows)
        or len(seen) + len(panel["control"]) != m.contest.q.ROWS
        or any(votes[k] != v for k, v in result.items())
        or nominees(d)["jobs"] != d["forces"]["jobs"]
    ):
        raise ValueError("Changed rankings or choices")


def search(d, h, lab, data):
    f = d["library"]["features"]
    old = d["parents"]
    if (
        e.stamp(f) != e.bridge.SOURCE
        or d["wheels"]["features"]["chains"] != f["chains"][:20]
        or e.cut.edge.stamp(sorted(lab.stock.base)) != f["carbon_sha256"]
    ):
        raise ValueError("Changed source features")
    stock = e.Stock(
        frozenset(lab.stock.base),
        frozenset(i for chain in f["chains"] for i in chain[1]),
        m.prior.COMPOSITION,
        f,
        {},
    )

    roots = {s.START: dict(root=old["drawings"][s.START], calibration=calibration(d))}
    stages = d["menus"]
    for root, n in m.BRANCHES:
        key = s.key(root, n)
        panel = stages["panels"][key]
        if (
            panel["formula"] != list(s.formula(n))
            or panel["start"] != lab.starts[root]["carbon_sha256"]
            or len(panel["accepted"]) != m.INITIAL[n]
            or panel["count"] != len(panel["accepted"]) + sum(panel["rejections"].values())
            or not s.valid_hash(panel["menu"])
        ):
            raise ValueError("Unknown split menu")
    doc = s.review(h["menus"], stages, stock, roots, data)
    if doc["trials"] != doc["unique"] or e.encode(
        dict(**doc, archive=d["search"]["archive"])
    ) != e.encode(d["search"]):
        raise ValueError("Could not recover the original shortlist")
    ballots(d["questions"], h["questions"], d["votes"], d["controls"])
    election(d)
    return doc


def evaluate(d, h, lab, held):
    spec = d["fixture"]
    source = d["forces"]
    picks = nominees(d)
    root = calibration(d)
    graded = {}
    if set(held) != set(picks["jobs"]):
        raise ValueError("Changed physical panel")
    for name, item in held.items():
        job = picks["jobs"][name]
        drawing = source["drawings"][name]
        driver, wheel = lab.named(name)
        if (
            item["name"] != name
            or item["level"] != "middle"
            or item["plan"] != h["votes"]
            or driver.mass_mDa + wheel.mass_mDa != job["mass_mDa"]
            or drawing["follower"] != wheel.signature()
            or drawing["driver"] != driver.signature()
            or drawing["carbon_sha256"] != job["carbon_sha256"]
        ):
            raise ValueError("Different load case or gear")
        profile = dict(estimates=e.loads.estimates(root, job))
        result = e.cut.service.evaluate(item, 1070, profile, spec["fields"], spec["limits"])
        graded[name] = dict(**result, mass_mDa=job["mass_mDa"], fallback=False)
    table = motion.force.grade(picks, source["drawings"], graded)
    n = sum(r["saved"] for r in base.trial_rows(held))
    if (
        s.encode(graded) != s.encode(source["results"])
        or table != source["decision"]
        or n != source["states"]
        or n != source["repeated"]
    ):
        raise ValueError("Different signed grades or state counts")
    return graded


def launches(db, d, lab, nominal):
    report = d["drive"]
    panel = motion.panel(nominees(d), d["forces"], s.START)
    if panel != report["panel"] or report["drawings"][s.START] != d["earlier"]["drawings"][s.START]:
        raise ValueError("Different driving trial")
    nominal = dict(nominal) | {s.START: d["parents"]["results"][s.START]}
    names = [s.START, *panel["measure"]]
    if set(names) != set(report["drawings"]) or len(names) != len(set(names)):
        raise ValueError("Unexpected reuse of control trajectories")
    installed = m.installed(lab, report["drawings"])
    driver = drive.m.polar(lab.stock.driver)
    stream = iter(drive.shaft.records(db, m.RUN))
    per = {}
    measured = 0
    matched = []
    payload = {}
    for i, name in enumerate(names):
        desc = report["drawings"][name]
        if desc["mass_mDa"] != nominal[name]["mass_mDa"]:
            raise ValueError("Changed mass after static trial")
        rows = list(islice(stream, 64))
        data, amount, _ = drive.check(rows, desc, motion.light.MOUNT, driver, i * 64)
        for setup, trial, _, _ in rows:
            installed.release(setup, trial)
        measured += amount
        marks = {key: v for key, (_, v) in data.items()}
        matched.extend(drive.paired(m.role(name), name, data))
        per[name] = motion.light.paired(name, marks)
        if not i:
            prior = motion.prior.summarize(name, nominal[name], marks)
            sha = hashlib.sha256(
                drive.encode({name: original.raw_series(name, rows)}).encode()
            ).hexdigest()
            if (
                prior != report["reference_result"]
                or prior != d["earlier"]["results"][name]
                or sha != d["earlier"]["payload"]
            ):
                raise ValueError("Changed parent records")
        else:
            if motion.summarize(name, nominal[name], marks) != report["results"][name]:
                raise ValueError("Wrong launch credits")
            payload[name] = original.raw_series(name, rows)
    top = panel["selected"]
    if (
        next(stream, None) is not None
        or report["reused"] != 64
        or report["recorded"] != 64 * len(payload)
        or report["repeated"] != report["recorded"]
        or report["success"] != report["results"][top]["joint_pass"]
        or set(payload) != set(report["results"])
        or report["steps"] != sum(v["steps"] for v in report["results"].values())
        or hashlib.sha256(drive.encode(payload).encode()).hexdigest() != report["payload"]
    ):
        raise ValueError("Different direct motion records")
    compare(db, "matched", m.RUN, matched)
    changes = drive.contrast(per[top], nominal[top]["mass_mDa"], per[s.START], motion.MASS)
    if dict(**changes, static_gain=nominal[top]["successes"] - 8) != report["comparison"]:
        raise ValueError("Different drive comparison")
    return dict(launches=128, paired=len(matched), intervals=measured)


def dimensions(d):
    stages = sum(1 + p["rounds"] for p in d["search"]["panels"].values())
    return m.sizes(d["search"]["trials"], stages, d["votes"]["cases"], len(d["votes"]["jobs"]))


def run(db):
    d, h = joined.documents(db, m.PLANS)
    require(d, h)
    if db.counts != dimensions(d):
        raise ValueError("Wrong table sizes")
    lab = m.library(db)
    compare(db, "wheels", "geometry", m.index(lab))
    compare(db, "parents", "geometry", m.parents(d["parents"]))
    compare(db, "paths", "geometry", m.prior.repairs.paths(d["library"]["features"]))
    panel = search(d, h, lab, reconstruct(db))
    compare(db, "tickets", "search", m.tickets(d["votes"]))
    compare(db, "cases", "search", m.cases(d["questions"]))
    compare(db, "forecasts", "search", m.forecasts(d["votes"]))
    records = list(joined.rows(db, "holds", "middle"))
    saved = {row["gear"]: json.loads(row["record_json"]) for row in records}
    if list(base.trial_rows(saved)) != records:
        raise ValueError("Incomplete force states")
    outcomes = evaluate(d, h, lab, saved)
    compare(db, "loads", "middle", m.loads(outcomes))
    result = launches(db, d, lab, outcomes)
    decision = d["forces"]["decision"]
    return dict(
        **result,
        visits=panel["trials"],
        solved=panel["solved"],
        finalists=d["votes"]["cases"],
        signed=8 * len(saved),
        all_eight=decision["all_eight"],
        nominee=decision["selected"],
        joint=d["drive"]["success"],
        league=decision["primary"],
    )
