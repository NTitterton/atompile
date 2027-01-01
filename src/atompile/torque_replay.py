"""Independent checks for the Torque Levels tables, from starting atoms to bids."""

from __future__ import annotations

import json

import numpy as np

from . import cut_replay as base
from . import torque_levels as m

t, b, p, rest, joined = m.t, m.b, m.p, m.rest, m.joined


def sources(d, h):
    if (
        tuple(d) != tuple(m.PLANS)
        or tuple(h) != tuple(m.PLANS)
        or h["test"] != t.PIN
        or h["rules"] != b.PIN
        or h["shape"] != rest.shape.PIN
        or h["rest"] != rest.PIN
        or h["signs"] != p.PIN
        or h["recipe"] != m.recipe.PIN
    ):
        raise ValueError("Changed registered studies")
    for name, keys in (
        ("test", ("nominations", "four", "steps", "second", "rest")),
        ("rules", ("test", "signs", "four", "examples", "fit", "tokens")),
    ):
        for key in keys:
            item = m.PLANS[key]
            path = (
                "configs/" + item[6:] if item.startswith("rules-") else "reports/" + item
            ) + ".json"
            if d[name]["sources"][path] != h[key]:
                raise ValueError("Changed starting source")
    cfg = d["test"]
    prior = d["four"]
    f = d["fixture"]
    shift = d["rest"]
    if (
        tuple(cfg["arms"]) != t.ARMS
        or cfg["grid_pN_nm"] != list(t.GRID)
        or cfg["signs"] != list(m.LABELS)
        or cfg["mass_mDa"] != t.MASS
        or set(cfg["arms"].values()) != {k for k in prior["jobs"] if k.startswith("four-")}
        or prior["picks"] != h["nominations"]
        or prior["plan"] != h["panel"]
        or prior["jobs"] != d["nominations"]["jobs"]
        or prior["reference"] != h["fixture"]
        or not prior["library"] == f["simulator"] == d["steps"]["engine"] == cfg["engine"]
        or d["shape"]["source"] != h["steps"]
        or d["shape"]["states"] != d["steps"]["raw"]
        or d["shape"]["atoms"] != m.N
        or shift["source"] != h["released"]
        or shift["archive"] != d["released"]["raw"]
        or shift["plan"] != h["shape"]
        or d["released"]["source"] != h["steps"]
        or d["released"]["plan"] != h["shape"]
        or not shift["wheel"]
        == cfg["arms"]["original"]
        == cfg["arms"]["shifted"]
        == d["shape"]["gear"]
        or d["second"]["inputs"] != shift["states"]
        or d["second"]["protocol"] != rest.PIN
        or d["second"]["source"] != h["released"]
    ):
        raise ValueError("Changed wheel, rig or starting states")
    q = d["questions"]
    old = d["examples"]
    fit = d["fit"]
    v = d["choices"]
    if (
        old["protocol"] != p.PIN
        or len(old["training"]) != p.N
        or d["tokens"]["board"] != h["examples"]
        or fit["plan"]["inputs"] != h["examples"]
        or fit["plan"]["prompts"] != h["tokens"]
        or fit["adapters"] != 18
        or q["version"] != "torque-bids-questions-1"
        or q["protocol"] != b.PIN
        or q["training"]["protocol"] != p.PIN
        or q["training"]["plan"] != h["examples"]
        or q["training"]["training"] != h["fit"]
        or q["labels"] != list(m.LABELS)
        or q["shifts"] != list(p.SHIFTS)
        or len(q["cases"]) != 28
        or v["protocol"] != b.PIN
        or v["board"] != h["questions"]
        or v["scores"] != 34048
    ):
        raise ValueError("Changed sign training, bid rules or forecasts")


def require(d, h):
    sources(d, h)
    f = d["forces"]
    grade = d["result"]
    if (
        f["version"] != "tested-torque-1"
        or f["protocol"] != t.PIN
        or f["engine"] != d["test"]["engine"]
        or f["attempts"] != 320
        or f["baseline_checks"] != 24
        or f["runner"] != d["rules"]["sources"]["scripts/workshop/tested_torque.py"]
        or f["code"]["src/atompile/tested_torque.py"]
        != d["rules"]["sources"]["src/atompile/tested_torque.py"]
        or grade["version"] != "torque-bids-1"
        or grade["protocol"] != b.PIN
        or grade["board"] != h["questions"]
        or grade["choices"] != h["choices"]
        or grade["measurements"] != h["forces"]
        or grade["signs"] != b.DIRECTIONS
    ):
        raise ValueError("Changed torque trial or bid grade")


def panel(d):
    """Hold all target outcomes out of the prediction and bidding stages."""
    names = d["test"]["arms"]
    inputs = d["examples"]
    corpus = d["four"]["results"]
    cases = []
    refs = []
    reference = {}
    training = inputs["training"]
    published = {row["name"]: row["inputs"] for row in training if row["source"] == "four-cuts"}
    for level in t.GRID:
        for arm in b.ARMS:
            name = names[arm]
            values, history = b.proposal(corpus[name], level)
            row = dict(arm=arm, name=name, inputs=values)
            if level == b.HISTORY:
                if values != published[name]:
                    raise ValueError("Different historical inputs")
                reference[arm] = row
            else:
                cases.append(row)
                refs.append(history)
    old = list(reference.values())
    if not all(
        np.array_equal(x, y) for x, y in zip(b.workload(old), b.rules.readouts(old), strict=True)
    ):
        raise ValueError("Historical features differ")
    beta, freq = b.rules.fit(training)
    m, design = b.workload(cases)
    controls = {
        "frequency": np.full_like(m, freq),
        "spring": (m >= 0).astype(float),
        "soft-band": b.rules.bernoulli(m),
        "logistic": b.rules.bernoulli(design @ beta).reshape(m.shape),
        "measured": np.asarray(refs, dtype=float),
    }
    return cases, old, controls


def receipt(pin, doc, blocks, runs, rows, controls):
    if (
        len(runs) != 4
        or set(blocks) != {"0", "1"}
        or len({j["prefix"]["sha256"] for j in runs}) != 2
    ):
        raise ValueError("Expect two distinct prefixes, replayed twice")
    for pos, i in enumerate((0, 1, 1, 0)):
        b.inspect(runs[pos], pin, doc, i, pos >= 2, blocks[str(i)])
        if runs[pos]["prefix"]["sha256"] != runs[-pos - 1]["prefix"]["sha256"]:
            raise ValueError("Changed prefix")
    return dict(
        version="torque-bids-choices-1",
        protocol=b.PIN,
        board=pin,
        scores=b.CONTEXTS * len(b.policy.order(False)) * p.COLS * 2,
        blocks=blocks,
        runs=runs,
        decisions=b.choices(rows, controls, blocks),
    )


def predictions(d, h, blocks):
    cases, prior, controls = panel(d)
    q = d["questions"]
    groups = [prior, *(cases[idx] for idx in b.GROUPS)]
    if p.encode(q["cases"]) != p.encode(cases):
        raise ValueError("Changed estimates or torque order")
    for group, meta in zip(groups, [q["control"], *q["groups"]], strict=True):
        texts = [v["prompt"] for v in m.contexts(group)]
        if b.stamp(texts) != meta["prompts"] or len(texts) != meta["rows"]:
            raise ValueError("Changed GPT-OSS prompts")
    v = d["choices"]
    check = receipt(h["questions"], q, blocks, v["runs"], cases, controls)
    if p.encode(check) != p.encode(v):
        raise ValueError("Changed predictions or bids")
    return cases, check["decisions"]


def setup(d, lab, zeros, frames, history):
    cfg = d["test"]
    panel = d["panel"]
    fixture = d["fixture"]
    group = panel["drawings"]["four"]
    info = dict(fields=fixture["fields"], limits=fixture["limits"], profiles={}, drawings={})
    refs = {}
    for arm in t.ARMS:
        name = cfg["arms"][arm]
        drawing = d["four"]["drawings"][name]
        part = lab.follower(name)
        ids = lab.removed(name)
        selected = next(row for row in group if row["paths"] == drawing["paths"])
        # Shifted is a previously audited release. Its displacement is measured
        # relative to A. Only the four fresh equilibria use the zero-state audit.
        status = (
            t.service.arc.recovery.decision(zeros[arm], info["limits"])["status"]
            if arm == "shifted"
            else t.service.arc.point(zeros[arm], 0, info["limits"])
        )
        if (
            drawing["follower"] != part.signature()
            or drawing["driver"] != lab.driver.signature()
            or drawing["mass_mDa"] != t.MASS
            or drawing["removed"] != ids
            or drawing["carbon_sha256"] != selected["carbon_sha256"]
            or selected["status"] != "eligible"
            or status != "resolved"
        ):
            raise ValueError("Changed four-cut drawing or equilibrium")
        info["drawings"][name] = drawing
        info["profiles"][name] = dict(
            mass_mDa=t.MASS, estimates=m.old.rank.score.estimates(panel["features"], selected)
        )
        refs[arm] = zeros[arm]["record"]
    records = {k: refs[a] for k, a in m.ORIGINS.items()}
    rest.freeze(d["rest"], lab.follower(d["rest"]["wheel"]), frames, records)
    known = {arm: history[arm + "-1070"]["directions"] for arm in t.KNOWN}
    if known["original"]["26+"]["release"] != zeros["shifted"]:
        raise ValueError("Wrong shifted equilibrium")
    checks = {}
    for arm in t.KNOWN:
        key = arm + "-1070"
        grades = t.trial(history[key], key, cfg, refs[arm], info, known)
        for tag, g in grades.items():
            if arm == "shifted":
                prior = d["second"]["results"]["B"][tag]["load"]
            else:
                prior = d["steps"]["results"][cfg["arms"][arm]]["half"][tag]
            if any(prior[k] != x for k, x in g.items() if k != "first_mdeg"):
                raise ValueError("Different historical path")
        checks[arm] = t.at_level(grades)
    return refs, info, known, checks


def trials(d, lab, zeros, frames, history, raw):
    refs, info, known, checks = setup(d, lab, zeros, frames, history)
    doc = d["forces"]
    origins = {k: v["state_sha256"] for k, v in refs.items()}
    if doc["origins"] != origins or doc["drawings"] != info["drawings"] or doc["history"] != checks:
        raise ValueError("Changed baseline measurements")
    scores = t.grade(raw, d["test"], refs, info, known)
    if any(p.encode(doc[k]) != p.encode(v) for k, v in scores.items()):
        raise ValueError("Changed signed load results")
    return scores


def grade(d, scores, votes):
    signs = []
    passed = {arm: [] for arm in b.ARMS}
    for peak in b.GRID:
        for arm in b.ARMS:
            row = scores["directions"][f"{arm}-{peak}"]
            signs.append([int(row[tag]["passed"]) for tag in m.LABELS])
            if all(signs[-1]):
                passed[arm].append(peak)
    if len(signs) * p.COLS != b.DIRECTIONS:
        raise ValueError("Wrong number of challenges")
    report = b.grade(np.array(signs), passed, votes)
    if any(p.encode(d["result"][k]) != p.encode(v) for k, v in report.items()):
        raise ValueError("Changed bid credit or prediction errors")
    return report


def overview(d):
    f = d["forces"]
    y = d["result"]
    return dict(
        drawings=len(f["drawings"]),
        origins=len(f["origins"]),
        signed=f["attempts"],
        checked=f["baseline_checks"],
        states=f["states"],
        peak=f["primary_and_secondary"]["highest_pN_nm"],
        scores=d["choices"]["scores"],
        offers=len(y["results"]) * len(b.ARMS),
        credit_pN_nm=y["results"]["league"]["mean_pN_nm"],
        advantage_pN_nm=y["primary_pN_nm"],
        brier=y["brier"]["league"],
    )


def run(db):
    d, h = joined.documents(db, m.PLANS)
    require(d, h)
    if db.counts != m.SIZES:
        raise ValueError("Changed inventory")
    cfg = d["test"]
    cases, votes = predictions(d, h, m.recover(db))
    base.compare(db, "training", "train", m.old.training(d["examples"]))
    base.compare(db, "inputs", "test", m.inputs(cases))
    for split in m.SIZES["questions"]:
        base.compare(db, "questions", split, m.questions(split, cases))
    base.compare(db, "contexts", "test", m.contexts(cases))
    for role in m.SIZES["decisions"]:
        base.compare(db, "decisions", role, m.decisions(role, cases, votes))
    lab = m.library(db)
    zeros = {r["arm"]: json.loads(r["record_json"]) for r in joined.rows(db, "starts", "test")}
    base.compare(db, "starts", "test", m.starts(cfg, zeros))
    frames = m.pair(db)
    for row, expected in zip(
        joined.rows(db, "states", "history"), m.states(d["rest"], frames), strict=True
    ):
        if row != expected:
            raise ValueError("Changed atomic state assignment")
    history = m.recover_paths(db, cfg, history=True)
    raw = m.recover_paths(db, cfg)
    scores = trials(d, lab, zeros, frames, history, raw)
    base.compare(db, "loads", "test", m.loads(cfg, scores))
    base.compare(db, "levels", "test", m.levels(cfg, scores))
    result = grade(d, scores, votes)
    base.compare(db, "bids", "test", m.bids(cfg, votes, result))
    return overview(d)
