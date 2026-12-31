"""Isolate what the common logit offset does to a bounded repair correction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import neighbor_results as grade
from .fetch import digest

m = grade.m
game = grade.game
study = grade.panel
SCALE = study.model.SCALE
SPEC = Path("configs/repair-centering.json")
PIN = "a806bd00106f56a039676763bfb74c6bb090b02b3603e40cf15597a75de8ecf8"
PLAN = Path("reports/repair-centering-choices.json")
OUT = Path("reports/repair-centering.json")


def settings():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed centering plan")
    rule = json.loads(SPEC.read_bytes())
    if (
        rule["version"] != "repair-centering-1"
        or tuple(rule["seeds"]) != tuple(m.SEEDS)
        or tuple(rule["cases"]) != m.CASES
        or tuple(rule["arms"]) != m.ARMS
        or rule["threshold"] != 0.99
        or rule["correction_starts"] != 0.5
    ):
        raise ValueError("Different correction threshold or players")
    for file, expected in rule["sources"].items():
        p = Path(file)
        if p.is_symlink() or digest(p) != expected:
            raise ValueError("Changed diagnostic input " + file)
    return rule


def correction(delta, prior, center):
    if (
        type(center) is not bool
        or delta.dtype != np.float32
        or prior.dtype != np.int64
        or delta.shape != prior.shape
        or delta.ndim != 2
        or not 1 <= len(delta) <= grade.N
        or delta.shape[1] != game.ACTIONS
        or not np.isfinite(delta).all()
        or np.any(prior > 20_000 * SCALE)
        or np.any(prior < -20_000 * SCALE)
    ):
        raise ValueError("Expected raw float32 differences for every legal action")
    z = delta.astype(np.float64)
    common = z.mean(1, keepdims=True)
    offset = np.tanh(z - common if center else z)
    values = 2.0 * prior / SCALE + offset
    summary = dict(
        scores=offset.size,
        saturated=int((np.abs(offset) > 0.99).sum()),
        width=float(np.std(offset, axis=1).mean()),
        mean_delta=float(common.mean()),
        median_delta=float(np.median(common)),
    )
    return m.a.logp(values), summary


def choose(prior, changes):
    if set(changes) != set(m.SEEDS):
        raise ValueError("Use every seed exactly once")
    votes = {}
    for centered in (False, True):
        stats = {}
        values = []
        for seed in m.SEEDS:
            score, stats[str(seed)] = correction(changes[seed], prior, centered)
            values.append(score)
        mixture = np.mean(np.stack(values), 0)
        chosen = mixture.argmax(1)
        if np.any(prior.max(1) - prior[np.arange(len(prior)), chosen] > SCALE):
            raise ValueError("Reversed more than one estimated start")
        votes["centered" if centered else "original"] = dict(
            actions=chosen.tolist(),
            seeds=stats,
            departures=int(np.sum(chosen != prior.argmax(1))),
            ties=int(np.sum((mixture == mixture.max(1, keepdims=True)).sum(1) > 1)),
        )
    votes["switches"] = int(
        np.count_nonzero(np.array(votes["centered"]["actions"]) != votes["original"]["actions"])
    )
    return votes


def menu(prior):
    """An optimistic bound. Include even boundary choices needing a limiting or tied score."""
    if (
        prior.ndim != 2
        or prior.shape[1] != game.ACTIONS
        or prior.dtype != np.int64
        or not len(prior)
        or np.any(prior > 20_000 * SCALE)
        or np.any(prior < -20_000 * SCALE)
    ):
        raise ValueError("Need 48 individual estimates")
    return prior.max(1, keepdims=True) - prior <= SCALE


def submission():
    conf = settings()
    pin = conf["sources"][str(study.PICKS)]
    panel, _, record, _, fits = grade.submission(pin)
    words = panel["drafts"]
    data = grade.archive(grade.SCORES, record["logits"], grade.SCORE_LIMIT)
    cols = m.legal(words)
    prior = study.model.Prior(study.model.LOCAL, tuple(fits["weights"]["neighbors"])).scores(words)
    notes = {}
    for mode in m.CASES:
        table = m.read(data[mode], len(words))
        base = np.take_along_axis(table["base"][:, :64], cols, axis=1)
        submitted = m.choices(record["picks"], mode)
        teams = {}
        for role in m.ARMS:
            delta = {}
            for seed in m.SEEDS:
                key = "corrected-" + m.a.label(seed, role)
                raw = np.take_along_axis(table[key], cols, axis=1)
                delta[seed] = m.old.difference(raw, base)
            teams[role] = choose(prior, delta)
            if teams[role]["original"]["actions"] != submitted["corrected-" + role]:
                raise ValueError("Could not recover the original choices")
        notes[mode] = teams
    allowed = menu(prior)
    if prior.argmax(1).tolist() != record["picks"]["controls"]["neighbors"]:
        raise ValueError("Changed geometric estimate")
    return dict(
        version="repair-centering-choices-1",
        source=digest(Path(__file__)),
        rules=PIN,
        picks=pin,
        candidates=int(allowed.sum()),
        unopposed=int(np.sum(allowed.sum(1) == 1)),
        rule=prior.argmax(1).tolist(),
        cases=notes,
    ), allowed


def evaluate(plan, allowed, initial, options):
    if (
        plan["rules"] != PIN
        or allowed.shape != (len(initial), game.ACTIONS)
        or len(options) != len(initial)
        or not 2 <= len(initial) <= grade.N
        or allowed.dtype != bool
        or not allowed.any(1).all()
    ):
        raise ValueError("Invalid matched outcomes")
    rows = []
    for i, (before, changes) in enumerate(zip(initial, options, strict=True)):
        if len(before) != 1 or len(changes) != game.ACTIONS:
            raise ValueError("Incomplete matched outcomes")
        edits = [
            dict(grade.reference.compare(before[0].passed, z.passed), action=j)
            for j, z in enumerate(changes)
        ]
        rule = plan["rule"][i]
        if not allowed[i, rule]:
            raise ValueError("Prior optimum must be reachable")
        methods = dict(
            best=max(edits, key=lambda x: x["gain"]),
            available=max(
                (item for j, item in enumerate(edits) if allowed[i, j]), key=lambda x: x["gain"]
            ),
            neighbors=edits[rule],
        )
        for case in m.CASES:
            for role in m.ARMS:
                for k in ("original", "centered"):
                    index = plan["cases"][case][role][k]["actions"][i]
                    if (
                        type(index) is not int
                        or index not in range(game.ACTIONS)
                        or not allowed[i, index]
                    ):
                        raise ValueError("Choice beyond the correction bound")
                    methods[f"{case}-{role}-{k}"] = edits[index]
        rows.append(dict(methods=methods))
    methods = {k: grade.reference.totals(rows, [k]) for k in rows[0]["methods"]}
    compare = {}
    for role in m.ARMS:
        target = f"observed-{role}-centered"
        compare[role] = {
            k: grade.paired(grade.extract(rows, target), grade.extract(rows, name))
            for k, name in (
                ("original", f"observed-{role}-original"),
                ("neighbors", "neighbors"),
                ("swapped", f"swapped-{role}-centered"),
            )
        }
    return dict(methods=methods, comparisons=compare)


def score(pin, original):
    if (
        PLAN.is_symlink()
        or digest(PLAN) != pin
        or grade.OUT.is_symlink()
        or digest(grade.OUT) != original
    ):
        raise ValueError("Supply the published diagnostic and main grades")
    plan, allowed = submission()
    if grade.encode(plan) != PLAN.read_bytes():
        raise ValueError("Changed diagnostic choices")
    answers = json.loads(grade.OUT.read_bytes())
    if answers["picks"] != plan["picks"] or answers["rules"] != study.PIN:
        raise ValueError("Different main experiment")
    draws = json.loads(study.PLAN.read_bytes())
    _, initial = grade.observations("initial", draws, answers["plan"])
    doc, options = grade.observations("alternatives", draws, answers["plan"], plan["picks"])
    if answers["measurements"] != game.stamp(doc):
        raise ValueError("Different alternatives")
    evidence = evaluate(plan, allowed, initial, options)
    totals = evidence["methods"]
    for case in m.CASES:
        source = answers["cases"][case]["methods"]
        for name in ("neighbors", "best", *m.ARMS):
            ident = name in ("neighbors", "best")
            first = totals[name if ident else f"{case}-{name}-original"]
            if grade.encode(first) != grade.encode(source[name if ident else "corrected-" + name]):
                raise ValueError("Changed original outcomes")
    return dict(
        version="repair-centering-1",
        rules=PIN,
        proposals=pin,
        reference=original,
        **evidence,
    )
