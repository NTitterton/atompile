"""Forecast all eight signed load tests and choose one to inspect.

A request never contains observed outcomes or a drawing identifier. Predictions
within a wheel are related. Do not multiply them to predict a complete pass.
"""

from __future__ import annotations

import numpy as np

from . import balanced_cuts as m

p, c = m.p, m.c
POLICIES = ("base", *p.STAGES)
SEEDS = p.SEEDS
VIEWS = len(p.SHIFTS)
FIELDS = ("mass_mDa", "nominal_pN_nm", "estimate_udeg")


def question(request):
    """Check the three registered physical quantities. Preserve the canonical order."""
    if (
        type(request) is not dict
        or set(request) != set(FIELDS)
        or type(request["estimate_udeg"]) is not list
    ):
        raise ValueError("Use mass_mDa, nominal_pN_nm and eight ordered integers in estimate_udeg")
    c.rules.readouts([dict(inputs=request)])
    return dict(
        mass_mDa=request["mass_mDa"],
        nominal_pN_nm=request["nominal_pN_nm"],
        estimate_udeg=request["estimate_udeg"].copy(),
    )


def required(policy, seed):
    if policy not in POLICIES or (
        seed is not None and (type(seed) is not int or seed not in SEEDS or policy == "base")
    ):
        raise ValueError("Choose a sign model and optional trained seed")
    seeds = () if policy == "base" else SEEDS if seed is None else (seed,)
    return ["base", *(f"{role}-{policy}-{s}" for s in seeds for role in c.ROLES)]


def index(i):
    if type(i) is not int or not 0 <= i < p.TEST:
        raise ValueError("Use a wheel index from 0 through 195")
    return i


def location(i):
    """Readout block, then start offset of the four orders within that block."""
    pos = index(i) * VIEWS
    return (0, pos) if pos < c.CONTEXTS[0] else (1, pos - c.CONTEXTS[0])


def choose(raw, i, policy, seed):
    block, start = location(i)
    enc = c.CONTEXTS[block]
    result = {}
    for key in required(policy, seed):
        v = raw[key]
        if v.shape != (enc, p.COLS * 2):
            raise ValueError("Different readout block length")
        result[key] = v[start : start + VIEWS]
    return result


def summary(values):
    average = values.mean(axis=0)
    return dict(
        values=average.tolist(),
        by_order=values.tolist(),
        mean_range=float(np.ptp(values, axis=0).mean()),
    )


def describe(request, policy, seed, logits):
    """Undo the four presentation orders before averaging probabilities across views."""
    x = question(request)
    if set(logits) != set(required(policy, seed)) or any(
        not isinstance(z, np.ndarray)
        or z.dtype != np.float32
        or z.shape != (VIEWS, p.COLS * 2)
        or not np.isfinite(z).all()
        for z in logits.values()
    ):
        raise ValueError("Need four finite binary32 readouts per player")
    neutral = np.concatenate([logits["base"]] * 2, axis=1)
    probe = None
    if policy == "base":
        odds = c.game.split(neutral)[0]
        forecast = c.rules.physical(c.rules.bernoulli(odds))[0]
    else:
        margin = c.rules.views([dict(inputs=x)])
        forecasts = []
        inspections = []
        for k in SEEDS if seed is None else (seed,):
            pair = np.concatenate([logits[f"{role}-{policy}-{k}"] for role in c.ROLES], axis=1)
            predicted, log_weights = c.game.policies(pair, neutral, margin)
            forecasts.append(c.rules.physical(c.rules.bernoulli(predicted))[0])
            inspections.append(c.rules.physical(np.exp(log_weights))[0])
        forecast = np.mean(forecasts, axis=0)
        probe = summary(np.mean(inspections, axis=0))
        probe["first"] = p.LABELS[int(np.argmax(probe["values"]))]
    pred = summary(forecast)
    pred["expected_passes"] = sum(pred["values"])
    return dict(
        request=x,
        policy=policy,
        seed=seed,
        signs=list(p.LABELS),
        shifts=list(p.SHIFTS),
        forecaster=pred,
        inspector=probe,
    )


def recorded(db, i=0, policy="league", seed=None):
    """Query Balanced Cuts using just inputs/test and readouts/test."""
    index(i)
    order = required(policy, seed)
    inputs = list(m.joined.rows(db, "inputs", "test"))
    if len(inputs) != p.TEST or inputs[i]["id"] != i:
        raise ValueError("Unexpected question order")
    request = question({k: inputs[i][k] for k in FIELDS})
    scores = {k: [] for k in order}
    for row in m.joined.rows(db, "readouts", "test"):
        key = row["player"]
        if row["id"] == i and key in scores:
            values = scores[key]
            if len(values) >= VIEWS or row["shift"] != p.SHIFTS[len(values)]:
                raise ValueError("Duplicate or displaced sign order")
            values.append(row["logits"])
    logits = {k: np.asarray(v, dtype=np.float32) for k, v in scores.items()}
    return dict(index=i, **describe(request, policy, seed, logits))
