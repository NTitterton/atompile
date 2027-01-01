"""Independent NumPy replay of both policy objectives and all digit derivatives."""

from __future__ import annotations

import numpy as np

from . import brake_players as p

COLS = 2 * p.COLS * 2
LOSS = (
    "designer_loss",
    "inspector_loss",
    "mean_score",
    "defended",
    "regret",
    "worst_opening_regret",
    "designer_kl",
    "inspector_kl",
)


def utility(table):
    if (
        not isinstance(table, np.ndarray)
        or table.dtype != np.int64
        or table.ndim != 3
        or not len(table)
        or table.shape[1:] != (16, 16)
        or np.min(table) < 0
        or np.max(table) > p.DIVISOR
    ):
        raise ValueError("Wrong payoff table")
    return table / p.DIVISOR


def logsoft(v):
    a = v - v.max(axis=-1, keepdims=True)
    return a - np.log(np.exp(a).sum(axis=-1, keepdims=True))


def margins(z):
    if (
        not isinstance(z, np.ndarray)
        or z.dtype != np.float32
        or z.ndim != 2
        or not len(z)
        or z.shape[1] not in (COLS, COLS // 2)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Need all paired digit scores")
    return z[:, 1::2].astype(np.float64) - z[:, ::2].astype(np.float64)


def policies(z, base):
    n = len(z)
    if z.shape != (n, COLS) or base.shape != z.shape:
        raise ValueError("Expected both players")
    a = (margins(z) - margins(base)).reshape(n, 2, 16)
    lp = logsoft(a)
    return lp[:, 0], lp[:, 1]


def score_derivative(probability, loss):
    return probability * (loss - (probability * loss).sum(1, keepdims=True))


def replay(bank, idx, raw, neutral, cfg, phase, *, anchors=None):
    """The opponent and supervised logits are constants for each partial derivative."""
    if (
        phase not in p.STAGES
        or (anchors is None) != (phase == "supervised")
        or not len(idx)
        or len(idx) != len(raw)
    ):
        raise ValueError("Wrong stage, audience or row count")
    values = utility(bank[idx])
    cost = values.max(1, keepdims=True) - values
    a, b = policies(raw, neutral)
    u, v = (a, b) if anchors is None else policies(*anchors)
    if u.shape != a.shape or v.shape != b.shape:
        raise ValueError("Wrong number of anchors")
    x, y = np.exp(a), np.exp(b)
    left, right = (np.exp(u), np.exp(v)) if phase == "fixed" else (x, y)
    w, r = cfg["designer_live"], cfg["inspector_live"]
    offer = w * right + (1 - w) / 16
    oppose = r * left + (1 - r) / 16
    expected = np.einsum("ijk,ik->ij", values, offer)
    regret = np.einsum("ijk,ij->ik", cost, oppose)
    avg = values.mean(2)
    overall = (x * avg).sum(1)
    targeted = (x * expected).sum(1)
    earned = (y * regret).sum(1)
    peak = regret.max(1)
    kl = (x * (a - u)).sum(1)
    kq = (y * (b - v)).sum(1)
    if phase == "supervised":
        good = np.exp(logsoft(avg / cfg["designer_temperature"]))
        bad = np.exp(logsoft(cost.mean(1) / cfg["inspector_temperature"]))
        loss = -(good * a).sum(1)
        inspect = -(bad * b).sum(1)
        ga, gb = x - good, y - bad
    else:
        c, h, m = cfg["designer_kl"], cfg["tester_kl"], cfg["multiplier"]
        loss = m * (c * kl - targeted)
        inspect = m * (h * kq - earned)
        ga = m * score_derivative(x, c * (a - u) - expected)
        gb = m * score_derivative(y, h * (b - v) - regret)
    metrics = np.column_stack([loss, inspect, overall, targeted, earned, peak, kl, kq])
    grad = np.concatenate((ga, gb), axis=1) / len(idx)
    digits = np.stack((-grad, grad), axis=2).reshape(len(idx), COLS)
    if not np.isfinite(metrics).all() or not np.isfinite(digits).all():
        raise ValueError("Nonfinite game replay")
    return metrics, digits.astype(np.float32)
