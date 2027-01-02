"""Replay the complete two-carbon study with and without a qualifying wheel."""

from __future__ import annotations

import hashlib
import json
from itertools import islice

from . import gap_repairs as m
from . import refill_drive as motion
from . import second_replay as parent
from . import split_replay as original

s, e, joined = m.s, m.e, m.joined
base, drive = original.base, original.drive
compare = base.compare
ballots = parent.ballots


def require(d, h):
    force = d["forces"]
    present = force["decision"]["selected"] is not None
    expected = {**m.PLANS, **(m.DRIVE if present else {})}
    if tuple(d) != tuple(expected) or tuple(h) != tuple(expected):
        raise ValueError("Different physical coverage")
    prompt = d["questions"]
    vote = d["votes"]
    cfg = d["rules"]
    prior = cfg["sources"]
    sources = dict(
        menus=h["menus"],
        search=h["search"],
        training=m.contest.q.FIT,
        schedules=m.contest.q.SCHEDULE,
    )
    if (
        h["rules"] != s.PIN
        or h["protocol"] != motion.prior.PIN
        or h["source"] != e.PIN
        or h["recipe"] != m.recipe.PIN
        or h["wheels"] != d["source"]["sources"]["reports/four-cuts-list.json"]
        or h["library"] != d["source"]["sources"]["reports/restored-paths-list.json"]
        or h["benchmark"] != prior["reports/split-paths.json"]
        or h["parents"] != prior["reports/second-split.json"]
        or h["previous"] != prior["reports/second-split-search.json"]
        or d["previous"]["archive"] != prior["reports/second-split-search.json.gz"]
        or h["menus"] != d["search"]["menus"]
        or d["parents"]["search"] != h["previous"]
        or d["parents"]["decision"]["selected"] != s.START
        or any(
            d[k]["protocol"] != s.PIN for k in ("menus", "search", "questions", "votes", "forces")
        )
        or prompt["panel"]["search"] != h["search"]
        or prompt["panel"]["sources"] != sources
        or prompt["reader"] != vote["reader"]
        or vote["sources"] != sources
        or vote["questions"] != h["questions"]
        or vote["controls"] != h["controls"]
        or d["controls"]["questions"] != h["questions"]
        or d["controls"]["study"] != m.contest.STUDY
        or force["search"] != h["search"]
        or force["plan"] != h["questions"]
        or force["picks"] != h["votes"]
        or force["menus"] != h["menus"]
        or force["controls"] != h["controls"]
        or force["tickets"] != vote["tickets"]
        or force["complete"] != d["search"]["panels"]["restore"]["complete"]
        or force["nominal_pN_nm"] != 1070
    ):
        raise ValueError("Different questions, parent or votes")
    if present:
        report = d["drive"]
        if (
            h["earlier"] != prior["reports/split-drive.json"]
            or report["protocol"] != s.PIN
            or report["reference"] != h["earlier"]
            or report["source"] != h["forces"]
            or report["picks"] != h["votes"]
            or report["search"] != h["search"]
        ):
            raise ValueError("Different comparison control or drive")


def reconstruct(db):
    data = {k: [] for k in s.GROUPS}
    for r in joined.rows(db, "springs", "search"):
        data[r["group"]].append({k: r[k] for k in ("carbon_sha256", "margin", "k_A2")})
    compare(db, "springs", "search", m.springs(data))
    return data


def calibration(d):
    old = d["parents"]
    record = old["results"][s.START]
    angles = {tag: record["directions"][tag]["along_mdeg"] for tag in e.TAGS}
    if (
        old["decision"]["selected"] != s.START
        or record["successes"] != 6
        or not old["decision"]["diagnostic"]
        or {tag for tag, v in angles.items() if v > 40} != {"26+", "26-"}
        or old["decision"]["by_design"][s.START]["returned"] != 8
    ):
        raise ValueError("Not the selected static miss")
    return dict(k_A2=old["jobs"][s.START]["k_A2"], angles_mdeg=angles)


def nominees(d):
    full = d["search"]["panels"]["restore"]["complete"]
    voted = d["votes"]
    jobs = {k: v for k, v in d["search"]["jobs"].items() if k in voted["jobs"] or k in full}
    return dict(complete=full, tickets=voted["tickets"], jobs=jobs)


def election(d):
    panel = d["questions"]["panel"]
    rows, groups = m.contest.competitors(d["search"])
    if rows != panel["cases"] or groups != panel["groups"]:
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


def search(d, h, lab, earlier, data):
    f = d["library"]["features"]
    if (
        e.stamp(f) != e.bridge.SOURCE
        or d["wheels"]["features"]["chains"] != f["chains"][:20]
        or e.cut.edge.stamp(sorted(lab.stock.base)) != f["carbon_sha256"]
    ):
        raise ValueError("Different source carbon indices")
    old = d["parents"]
    # Fingerprint the ordered projection of the registered Second Split search and force panel.
    if s.stamp(earlier) != "9a07afb673b9ac2023faf6dbd7e01efc5400f70e6f33aa2e7385d2c5f18e5196":
        raise ValueError("Changed prior search order or measured flags")
    seen = {r["carbon_sha256"] for r in earlier}
    known = {r["carbon_sha256"] for r in earlier if r["measured"]}
    if (
        len(seen) != len(earlier)
        or len(earlier) != d["previous"]["unique"]
        or len(seen) != m.PRIOR
        or known != {r["carbon_sha256"] for r in old["drawings"].values()}
    ):
        raise ValueError("Inconsistent earlier coverage")
    root = dict(
        root=old["drawings"][s.START], known=known, previous=seen, calibration=calibration(d)
    )
    plan = d["menus"]
    for group in s.GROUPS:
        menu = plan["panels"][group]
        if (
            menu["start"] != root["root"]["carbon_sha256"]
            or menu["formula"] != list(s.formula(group))
            or (menu["count"], len(menu["accepted"])) != s.TOTALS[group]
            or menu["count"] != len(menu["accepted"]) + sum(menu["rejections"].values())
            or not s.valid_hash(menu["menu"])
        ):
            raise ValueError("Changed composition or accepted repairs")
    result = s.review(h["menus"], plan, lab.rules, {s.START: root}, data)
    if (
        result["trials"] != m.TOTAL
        or result["trials"] != result["unique"]
        or s.encode(dict(**result, archive=d["search"]["archive"])) != s.encode(d["search"])
    ):
        raise ValueError("Changed repair shortlist")
    ballots(d["questions"], h["questions"], d["votes"], d["controls"])
    election(d)
    return result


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
    panel = motion.panel(nominees(d), d["forces"], m.REFERENCE)
    if (
        panel != report["panel"]
        or report["drawings"][m.REFERENCE] != d["earlier"]["drawings"][m.REFERENCE]
    ):
        raise ValueError("Different driving trial")
    nominal = dict(nominal) | {m.REFERENCE: d["benchmark"]["results"][m.REFERENCE]}
    names = [m.REFERENCE, *panel["measure"]]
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
    changes = drive.contrast(per[top], nominal[top]["mass_mDa"], per[m.REFERENCE], motion.MASS)
    if dict(**changes, static_gain=nominal[top]["successes"] - 8) != report["comparison"]:
        raise ValueError("Different drive comparison")
    return dict(launches=128, paired=len(matched), intervals=measured)


def dimensions(d):
    return m.sizes(len(nominees(d)["jobs"]), d["forces"]["decision"]["selected"] is not None)


def run(db):
    d, h = joined.documents(db, m.layout(db))
    require(d, h)
    if db.counts != dimensions(d):
        raise ValueError("Wrong table sizes")
    lab = m.library(db)
    compare(db, "wheels", "geometry", m.index(lab))
    compare(db, "parents", "geometry", m.parents(d["benchmark"], d["parents"]))
    compare(db, "paths", "geometry", m.prior.repairs.paths(d["library"]["features"]))
    compare(db, "edits", "geometry", m.edits(d["menus"]))
    earlier = list(joined.rows(db, "earlier", "geometry"))
    panel = search(d, h, lab, earlier, reconstruct(db))
    compare(db, "tickets", "search", m.tickets(d["votes"]))
    compare(db, "cases", "search", m.cases(d["questions"]))
    compare(db, "forecasts", "search", m.forecasts(d["votes"]))
    records = list(joined.rows(db, "holds", "middle"))
    saved = {row["gear"]: json.loads(row["record_json"]) for row in records}
    if list(base.trial_rows(saved)) != records:
        raise ValueError("Incomplete force records")
    outcomes = evaluate(d, h, lab, saved)
    compare(db, "loads", "middle", m.loads(outcomes))
    result = (
        launches(db, d, lab, outcomes) if "drive" in d else dict(launches=0, paired=0, intervals=0)
    )
    decision = d["forces"]["decision"]
    return dict(
        **result,
        visits=panel["trials"],
        solved=panel["solved"],
        finalists=d["votes"]["cases"],
        signed=8 * len(saved),
        all_eight=decision["all_eight"],
        nominee=decision["selected"],
        joint=d["drive"]["success"] if "drive" in d else None,
        restoration=decision["primary"],
        tested=decision["distinct"],
    )
