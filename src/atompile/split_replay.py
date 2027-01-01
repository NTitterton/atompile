"""Verify a downloaded Split Gears study without rerunning a simulator."""

from __future__ import annotations

import hashlib
import json
from itertools import islice

from . import cut_replay as base
from . import light_replay as drive
from . import split_drive as motion
from . import split_gears as m

s, e, w, joined = m.s, m.e, m.window, m.joined
compare = base.compare


def require(d, h):
    if tuple(d) != tuple(m.PLANS) or tuple(h) != tuple(m.PLANS):
        raise ValueError("Missing split plans")
    cfg = d["rules"]
    if (
        h["rules"] != s.PIN
        or h["protocol"] != motion.PIN
        or h["neighbors"] != w.PIN
        or h["source"] != e.PIN
        or h["recipe"] != m.recipe.PIN
        or h["parents"] != cfg["sha256"]
        or h["parents"] != cfg["sources"][str(e.RESULT)]
        or h["wheels"] != d["source"]["sources"]["reports/four-cuts-list.json"]
        or h["library"] != d["source"]["sources"]["reports/restored-paths-list.json"]
        or h["menus"] != d["search"]["menus"]
        or h["search"] != d["forces"]["search"]
        or d["forces"]["protocol"] != s.PIN
        or d["search"]["protocol"] != s.PIN
        or d["menus"]["protocol"] != s.PIN
        or d["forces"]["jobs"] != d["search"]["jobs"]
        or d["protocol"]["reference"] != w.PARENT
        or h["forces"] != d["window"]["nominal"]
        or d["window"]["protocol"] != w.PIN
        or d["window"]["source"] != d["neighbors"]["sources"]
        or d["control"]["source"] != h["parents"]
        or d["control"]["selected"] != w.PARENT
        or d["earlier"]["choice"] != h["control"]
        or d["earlier"]["source"] != h["parents"]
        or d["drive"]["source"] != h["forces"]
        or d["drive"]["reference"] != h["earlier"]
        or d["drive"]["protocol"] != motion.PIN
        or d["drive"]["search"] != h["search"]
    ):
        raise ValueError("Changed source or trial protocol")
    for k in ("cuts", "parents", "search"):
        if h[k] != d["neighbors"]["sources"]["reports/" + m.PLANS[k] + ".json"]:
            raise ValueError("Changed load control or search")
    if d["neighbors"]["sha256"] != d["window"]["drawings"]:
        raise ValueError("Changed load window drawings")


def reconstruct(db):
    """Rejoin all 4,760 visits, preserving order within and across generations."""
    data = {s.key(*key): [] for key in m.BRANCHES}
    items = iter(
        zip(joined.rows(db, "edits", "geometry"), joined.rows(db, "springs", "search"), strict=True)
    )
    for stage in joined.rows(db, "stages", "search"):
        root, n, g, count = (stage[k] for k in ("root", "loss", "generation", "count"))
        branch = data[s.key(root, n)]
        if g != len(branch) or type(count) is not int or not 1 <= count <= 330:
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
            margin = {a: score[a + "_margin"] for a in s.ANCHORS}
            block["rows"].append(
                dict(**s.identity(edit), margin=margin, k_A2=score["k_A2"], **(extra if g else {}))
            )
    if next(items, None) is not None:
        raise ValueError("Extra spring or geometry")
    compare(db, "stages", "search", m.stages(data))
    compare(db, "edits", "geometry", m.edits(data))
    compare(db, "springs", "search", m.springs(data))
    return data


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
    roots = {
        k: dict(root=old["drawings"][k], calibration=s.calibration(old, stock, k)) for k in s.STARTS
    }
    stages = d["menus"]
    for root, n in m.BRANCHES:
        key = s.key(root, n)
        panel = stages["panels"][key]
        if (
            panel["formula"] != list(s.formula(n))
            or panel["start"] != lab.starts[root]["carbon_sha256"]
            or panel["count"] != len(panel["accepted"]) + sum(panel["rejections"].values())
            or not s.valid_hash(panel["menu"])
            or len(data[key]) != s.DEPTH + 1
        ):
            raise ValueError("Unknown split menu")
    doc = s.review(h["menus"], stages, stock, roots, data)
    if (
        doc["trials"] != m.COUNT
        or doc["unique"] != m.DISTINCT
        or len(doc["jobs"]) != 17
        or e.encode(dict(**doc, archive=d["search"]["archive"])) != e.encode(d["search"])
    ):
        raise ValueError("Could not recover the original nominees")
    for name, item in doc["jobs"].items():
        if item["removed"] != d["forces"]["drawings"][name]["removed"]:
            raise ValueError("Changed selected gear")
    return doc


def static_inputs(d, h, name):
    if name == w.CONTROL:
        (job,) = (x for x in d["wheels"]["drawings"]["one"] if x["paths"] == [2])
        return job, None, d["cuts"]["ranks"], d["cuts"]["results"][name]
    parent = name in s.STARTS
    doc = d["parents" if parent else "forces"]
    return (
        doc["jobs"][name],
        doc["drawings"][name],
        (doc["choices"] if parent else h["search"]),
        doc["results"][name],
    )


def evaluate(d, h, lab, histories):
    """Recover all 256 signed labels. Use the original upstream estimate on each drawing."""
    spec = d["fixture"]
    budget = w.roster(d["neighbors"], d["search"])
    known = d["forces"]
    window = d["window"]
    settings = d["library"]["features"]
    all_names = {*s.STARTS, *known["jobs"], w.CONTROL}
    if set(histories) != set(w.PHASES) or len(all_names) != 22 or budget != window["mass_mDa"]:
        raise ValueError("Missing load level or wrong geometry panel")
    graded = {}
    for key, n in w.PHASES.items():
        held = histories[key]
        if set(held) != (all_names if key == "middle" else set(budget)):
            raise ValueError("Wrong force panel")
        graded[key] = {}
        for name, item in held.items():
            job, drawing, pin, nominal = static_inputs(d, h, name)
            if (
                item["name"] != name
                or item["level"] != key
                or item["plan"] != (pin if key == "middle" else window["plan"])
                or s.encode(item["zero"]) != s.encode(histories["middle"][name]["zero"])
            ):
                raise ValueError("Unmatched state or assigned force")
            if key == "middle":
                driver, wheel = lab.named(name)
                if (
                    name in budget
                    and job["carbon_sha256"] != d["neighbors"]["sha256"][name]
                    or driver.mass_mDa + wheel.mass_mDa != nominal["mass_mDa"]
                ):
                    raise ValueError("Wrong carbon identity or mass")
                if drawing is not None and (
                    drawing["follower"] != wheel.signature()
                    or drawing["driver"] != driver.signature()
                    or job["carbon_sha256"] != drawing["carbon_sha256"]
                ):
                    raise ValueError("Different driven wheel")
            profile = dict(estimates=e.loads.estimates(settings, job))
            result = e.cut.service.evaluate(item, n, profile, spec["fields"], spec["limits"])
            observed = dict(**result, mass_mDa=nominal["mass_mDa"], fallback=False)
            w.outcomes(observed, n, nominal["mass_mDa"])
            if key == "middle" and s.encode(observed) != s.encode(nominal):
                raise ValueError("Different nominal grade")
            graded[key][name] = observed
    new = {k: graded["middle"][k] for k in known["jobs"]}
    score = motion.force.grade(d["search"], known["drawings"], new)
    selected = {k: {name: rows[name] for name in budget} for k, rows in graded.items()}
    states = sum(r["saved"] for r in base.trial_rows({k: histories["middle"][k] for k in new}))
    sides = sum(r["saved"] for level in w.NEW for r in base.trial_rows(histories[level]))
    if (
        s.encode(score) != s.encode(known["decision"])
        or known["states"] != states
        or known["repeated"] != states
        or window["states"] != sides
        or window["repeated"] != sides
        or window["reused"] != 40
        or s.encode(selected) != s.encode(window["results"])
        or w.grade(budget, selected) != window["decision"]
    ):
        raise ValueError("Different signed grades or level comparison")
    return graded


def raw_series(name, group):
    """Restore the grouping used to hash the original direct trajectories."""
    payload = []
    stream = iter(group)
    for key in motion.light.layout(name):
        item = dict(key=list(key), rows={})
        for axis in motion.drive.DIRECTIONS:
            setup, t, signal, _ = next(stream)
            release, record = drive.shaft.recover(t, signal)
            if setup["drawing"] != name or item.setdefault("release", release) != release:
                raise ValueError("Unmatched initial coordinates")
            item["rows"][axis] = record
        payload.append(item)
    return payload


def launches(db, d, lab, nominal):
    report = d["drive"]
    panel = motion.panel(d["search"], d["forces"], w.PARENT)
    if panel != report["panel"] or report["drawings"][w.PARENT] != d["earlier"]["drawing"]:
        raise ValueError("Different driving trial")
    names = [w.PARENT, *panel["measure"]]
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
        data, amount, checksum = drive.check(rows, desc, motion.light.MOUNT, driver, i * 64)
        for setup, trial, _, _ in rows:
            installed.release(setup, trial)
        measured += amount
        marks = {key: v for key, (_, v) in data.items()}
        matched.extend(drive.paired(m.role(name), name, data))
        per[name] = motion.light.paired(name, marks)
        if not i:
            prior = motion.light.result(d["control"], marks)
            if (
                prior != d["earlier"]["result"]
                or prior != report["reference_result"]
                or checksum != d["earlier"]["payload"]
            ):
                raise ValueError("Repeated control trajectories changed")
        else:
            if motion.summarize(name, nominal[name], marks) != report["results"][name]:
                raise ValueError("Wrong launch credits")
            payload[name] = raw_series(name, rows)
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
    against = {}
    for name in names:
        if name != top:
            change = drive.contrast(per[top], nominal[top]["mass_mDa"], per[name], e.MASS)
            against[name] = dict(
                **change,
                static_gain=nominal[top]["successes"] - nominal[name]["successes"],
                ancestor=name in panel["parents"],
            )
    if against != report["comparisons"]:
        raise ValueError("Changed control comparison")
    return dict(launches=64 * len(names), paired=len(matched), intervals=measured)


def dimensions(d):
    return m.sizes(len(d["drive"]["drawings"]))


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
    compare(db, "tickets", "search", m.tickets(panel))
    histories = {}
    for level in w.PHASES:
        records = list(joined.rows(db, "holds", level))
        saved = histories[level] = {row["gear"]: json.loads(row["record_json"]) for row in records}
        if list(base.trial_rows(saved)) != records:
            raise ValueError("Incomplete force states")
    outcomes = evaluate(d, h, lab, histories)
    for level, grades in outcomes.items():
        compare(db, "loads", level, m.loads(grades))
    result = launches(db, d, lab, outcomes["middle"])
    decision = d["forces"]["decision"]
    return dict(
        **result,
        visits=panel["trials"],
        unique=panel["unique"],
        solved=panel["solved"],
        finalists=len(panel["jobs"]),
        signed=8 * sum(map(len, histories.values())),
        all_eight=decision["all_eight"],
        nominee=decision["selected"],
        joint=d["drive"]["success"],
        qualified=d["window"]["decision"]["qualified"],
    )
