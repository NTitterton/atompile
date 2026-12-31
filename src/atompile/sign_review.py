"""Independent replay of squared-error play using NumPy and analytic gradients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import eight_signs as p
from . import sign_models as rules

COLS = 2 * p.COLS * 2
LOSS = (
    "forecast_loss",
    "inspector_loss",
    "brier",
    "defended",
    "challenged",
    "exploit",
    "forecast_kl",
    "inspector_kl",
)


@dataclass(frozen=True)
class Bank:
    m: np.ndarray
    y: np.ndarray


def lessons(rows):
    if len(rows) != p.N:
        raise ValueError("Expected 88 historical cases")
    raw = np.array([q["targets"] for q in rows])
    if raw.shape != (p.N, p.COLS) or raw.dtype.kind not in "iu" or not np.isin(raw, (0, 1)).all():
        raise ValueError("Need the past sign answers")
    order = [p.sequence(k) for k in p.SHIFTS]
    targets = raw[:, order].reshape(p.TRAIN, p.COLS).astype(np.float64)
    return Bank(rules.views(rows), targets)


def logsoft(x):
    centered = x - x.max(1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(1, keepdims=True))


def split(raw):
    if (
        raw.ndim != 2
        or raw.shape[1] != COLS
        or raw.dtype != np.float32
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Need both finite logits in both roles")
    values = raw.reshape(len(raw), 2, p.COLS, 2).astype(np.float64)
    return (values[:, :, :, 1] - values[:, :, :, 0]).transpose(1, 0, 2)


def policies(raw, neutral, margin):
    if (
        raw.shape != neutral.shape
        or margin.shape != (len(raw), p.COLS)
        or not np.isfinite(margin).all()
        or np.any(abs(margin) > 6)
    ):
        raise ValueError("Unaligned physical forecasts")
    f, q = split(raw) - split(neutral)
    return f + margin, logsoft(q)


def deriv(prob, cost):
    return prob * (cost - (prob * cost).sum(axis=1, keepdims=True))


def replay(bank, idx, raw, neutral, cfg, phase, *, anchors=None):
    if phase not in p.STAGES or (anchors is None) != (phase == "supervised") or not len(idx):
        raise ValueError("Missing or unexpected reference")
    m, y = bank.m[idx], bank.y[idx]
    a, b = policies(raw, neutral, m)
    u, v = (a, b) if anchors is None else policies(*anchors, m)
    f = rules.bernoulli(a)
    q = np.exp(b)
    other_f, other_q = (rules.bernoulli(u), np.exp(v)) if phase == "fixed" else (f, q)
    weights = (other_q + 1 / p.COLS) * 0.5
    squared = (f - y) ** 2
    attacked = (other_f - y) ** 2
    brier = squared.mean(axis=1)
    defend = (squared * weights).sum(axis=1)
    challenge = ((q + 1 / p.COLS) * attacked).sum(axis=1) * 0.5
    exploit = (q * attacked).sum(axis=1)
    kf = (f * (a - u) - np.logaddexp(0, a) + np.logaddexp(0, u)).mean(axis=1)
    kq = (q * (b - v)).sum(axis=1)
    if anchors is None:
        target = np.exp(logsoft(4 * (rules.bernoulli(m) - y) ** 2))
        loss = np.logaddexp(0, (1 - 2 * y) * a).mean(axis=1)
        value = -(target * b).sum(axis=1)
        ga = (f - y) / p.COLS
        gb = q - target
    else:
        c, h = cfg["designer_kl"], cfg["tester_kl"]
        loss = defend + c * kf
        value = -challenge + h * kq
        ga = f * (1 - f) * (2 * weights * (f - y) + c * (a - u) / p.COLS)
        gb = deriv(q, h * (b - v) - 0.5 * attacked)
    metrics = np.column_stack((loss, value, brier, defend, challenge, exploit, kf, kq))
    g = np.column_stack((ga, gb)) / len(idx)
    gradients = np.stack((-g, g), axis=-1).reshape(len(idx), COLS)
    if not np.isfinite(metrics).all() or not np.isfinite(gradients).all():
        raise ValueError("Nonfinite replay")
    return metrics, gradients.astype(np.float32)
