"""Physical support menus and a NumPy replay of the paired training loss and gradient."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import paired_supports as p

COLS = 20
LOSS = (
    "design_loss",
    "challenge_loss",
    "margin",
    "regret",
    "utility",
    "against_uniform",
    "design_kl",
    "challenge_kl",
    "design_ce",
    "challenge_ce",
)


@dataclass(frozen=True)
class Bank:
    prior: np.ndarray
    margin: np.ndarray


def inputs(rows):
    """The energy gain does not depend on the other options or the answer."""
    if not rows:
        raise ValueError("Expected some repair menus")
    values = np.asarray(
        [[int(option[-1]) for option in row["inputs"]["fills"]] for row in rows], np.float64
    )
    if values.shape != (len(rows), 4) or not np.isfinite(values).all() or np.min(values) < 0:
        raise ValueError("Expected one gain for each offered path")
    return np.arcsinh(values / 2000.0)


def presentations(x):
    if x.ndim < 2 or x.shape[1] != 4 or not len(x):
        raise ValueError("Expected four alternatives")
    return np.stack([np.roll(x, -s, axis=1) for s in p.SHIFTS], axis=1).reshape(-1, *x.shape[1:])


def physical(x):
    if x.ndim < 2 or len(x) % 4 or not len(x) or x.shape[1] != 4:
        raise ValueError("Missing query orientation")
    return np.stack([np.roll(x[s::4], s, axis=1) for s in p.SHIFTS], axis=1)


def lessons(rows, targets):
    if len(rows) != len(targets) or any(
        a["id"] != b["id"] or not a["id"].startswith("train-") or p.HOLDOUT in a["removed"]
        for a, b in zip(rows, targets, strict=True)
    ):
        raise ValueError("Only matched training inputs are allowed")
    raw = np.asarray([v["margins"] for v in targets])
    if (
        raw.dtype.kind != "i"
        or raw.shape != (len(rows), 4, 4)
        or np.min(raw) < p.FLOOR
        or np.max(raw) > -p.FLOOR
    ):
        raise ValueError("Expected sixteen clipped margins per menu")
    return Bank(presentations(inputs(rows)), presentations(raw.astype(np.float64) / p.SCALE))


def logsoft(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def contract(p, cost):
    return (p * cost).sum(axis=-1)


def derivative(p, cost):
    return p * (cost - contract(p, cost)[..., None])


def policies(raw, base, prior):
    if (
        raw.shape != base.shape
        or raw.shape != (len(prior), COLS)
        or prior.shape != (len(prior), 4)
        or base.dtype != np.float32
        or raw.dtype != np.float32
        or not all(np.isfinite(v).all() for v in (raw, base, prior))
    ):
        raise ValueError("Inconsistent support scores")
    delta = raw.astype(np.float64) - base.astype(np.float64)
    return logsoft(prior + delta[:, :4]), logsoft(delta[:, 4:].reshape(-1, 4, 4))


def replay(bank, idx, raw, neutral, cfg, phase, *, anchors=None):
    """Analytic derivatives with respect to both agents' float32 readouts."""
    teach = phase == "supervised"
    if (
        phase not in p.STAGES
        or (anchors is None) != teach
        or len(idx) != len(raw)
        or not len(raw)
        or np.min(idx) < 0
        or np.max(idx) >= len(bank.prior)
    ):
        raise ValueError("Different training data or missing anchors")
    prior, margin = bank.prior[idx], bank.margin[idx]
    a, b = policies(raw, neutral, prior)
    x, y = np.exp(a), np.exp(b)
    worst = margin.min(2)
    best = worst.max(1)
    top = np.exp(logsoft(worst / cfg["temperature_mdeg"]))
    attack = np.exp(logsoft(-margin / cfg["temperature_mdeg"]))
    teach_a = -contract(top, a)
    teach_b = -contract(attack, b).mean(1)
    scaled = (margin - best[:, None, None]) / cfg["reward_scale_mdeg"]
    transformed = np.tanh(scaled)
    payoff = (transformed + transformed.min(axis=-1, keepdims=True)) / 2
    live = contract(y, payoff)
    utility = contract(x, live)
    uniform = contract(x, payoff.mean(2))
    expected = contract(x, worst)
    d1 = x - top
    d2 = (y - attack) / 4
    if teach:
        k1 = k2 = np.zeros(len(x))
        first, second = teach_a, teach_b
    else:
        old_a, old_b = policies(*anchors, prior)
        u, v = (np.exp(old_a), np.exp(old_b)) if phase == "fixed" else (x, y)
        k1 = contract(x, a - old_a)
        k2 = contract(y, b - old_b).mean(1)
        pressure = (u + 0.25) / 2
        response = contract(v, payoff)
        da, db, keep = cfg["designer_kl"], cfg["tester_kl"], cfg["rehearsal"]
        first = -contract(x, response) + da * k1 + keep * teach_a
        second = contract(pressure, live) + db * k2 + keep * teach_b
        d1 = derivative(x, -response + da * (a - old_a)) + keep * d1
        d2 = derivative(y, pressure[..., None] * payoff + (db / 4) * (b - old_b)) + keep * d2
    metrics = np.column_stack(
        (first, second, expected, best - expected, utility, uniform, k1, k2, teach_a, teach_b)
    )
    grads = np.column_stack((d1, d2.reshape(len(idx), 16))) / len(idx)
    if not np.isfinite(metrics).all() or not np.isfinite(grads).all():
        raise ValueError("Nonfinite objective")
    return metrics, grads
