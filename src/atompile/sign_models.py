"""Matched physical and statistical controls for Eight Signs."""

from __future__ import annotations

import numpy as np

from . import eight_signs as d


def readouts(rows):
    if not rows:
        raise ValueError("Missing drawings")
    x = [r["inputs"] for r in rows]
    for q in x:
        if (
            set(q) != {"mass_mDa", "nominal_pN_nm", "estimate_udeg"}
            or len(q["estimate_udeg"]) != d.COLS
            or any(type(y) is not int or not 1000 <= y < 100000 for y in q["estimate_udeg"])
        ):
            raise ValueError("Wrong prior estimates")
        d.features(
            q["mass_mDa"],
            q["nominal_pN_nm"],
            {k: y / 1000 for k, y in zip(d.LABELS, q["estimate_udeg"], strict=True)},
        )
    a = np.asarray([v["estimate_udeg"] for v in x], np.float64) / 1000
    m = np.minimum(a - 20, 40 - a).clip(-6, 6)
    mass = np.asarray([(v["mass_mDa"] / 1000 - 122000) / 10000 for v in x])
    level = np.asarray([(v["nominal_pN_nm"] - 1070) / 195 for v in x])
    features = np.column_stack((m.mean(axis=1), m.min(axis=1), mass, level))
    common = np.repeat(features, d.COLS, axis=0)
    r = m.reshape(-1, 1)
    tags = np.tile(np.eye(d.COLS), (len(x), 1))
    design = np.column_stack((np.ones(len(r)), r, common, tags, tags * r))
    return m, design


def bernoulli(z):
    return np.exp(-np.logaddexp(0.0, -z))


def loss(x, y, b):
    score = x @ b
    return np.logaddexp(0.0, (1 - 2 * y) * score).sum() + 0.5 * (b[1:] @ b[1:])


def solve(x, y):
    """Newton iterations for convex L2-regularized logistic regression."""
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or x.shape[1] != 6 + 2 * d.COLS
        or not np.isfinite(x).all()
        or not (x[:, 0] == 1).all()
        or set(np.unique(y)) != {0, 1}
    ):
        raise ValueError("Need both classes and finite predictors")
    coef = np.zeros(x.shape[1])
    reg = np.eye(len(coef))
    reg[0, 0] = 0.0
    for _ in range(80):
        p = bernoulli(x @ coef)
        g = x.T @ (p - y) + reg @ coef
        if abs(g).max() < 1e-8:
            return coef
        h = x.T @ (x * (p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(h, g)
        start = loss(x, y, coef)
        # A full Newton step is accurate near the optimum where the
        # objective change can be smaller than floating-point roundoff.
        if step @ g < 1e-10:
            coef = coef - step
            continue
        for j in range(40):
            beta = 2.0 ** (-j)
            trial = coef - beta * step
            if loss(x, y, trial) <= start - 0.001 * beta * (step @ g):
                coef = trial
                break
        else:
            raise ValueError("Failed to reduce log loss")
    raise ValueError("Unconverged logistic control")


def fit(train):
    if len(train) != d.N:
        raise ValueError("Use all 88 archived load cases")
    _, x = readouts(train)
    y = np.array([r["targets"] for r in train])
    if y.shape != (d.N, d.COLS) or y.dtype.kind not in "iu" or not np.isin(y, (0, 1)).all():
        raise ValueError("Signed binary outcomes required")
    return solve(x, y.ravel().astype(np.float64)), float(y.mean())


def predict(rows, coef, rate):
    m, x = readouts(rows)
    if coef.shape != (x.shape[1],) or not np.isfinite(coef).all() or not 0.0 < rate < 1.0:
        raise ValueError("Bad logistic fit")
    return {
        "majority-frequency": np.full_like(m, rate),
        "in-band": (m >= 0).astype(float),
        "soft-band": bernoulli(m),
        "logistic": bernoulli(x @ coef).reshape(m.shape),
    }


def views(board):
    """Create four orders per case, with at most one set of labels in memory."""
    m, _ = readouts(board)
    sequence = np.array([d.sequence(k) for k in d.SHIFTS])
    return m[:, sequence].reshape(-1, d.COLS)


def physical(values):
    """Move the sign dimension back to canonical physical order, preserving views."""
    values = np.asarray(values)
    if (
        values.ndim < 2
        or not len(values)
        or values.shape[1] != d.COLS
        or len(values) % len(d.SHIFTS)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Four complete query orders required")
    return np.stack(
        [np.roll(values[i :: len(d.SHIFTS)], k, axis=1) for i, k in enumerate(d.SHIFTS)], axis=1
    )
