"""Replay the two designer objectives using only signed costs and model logits."""

from __future__ import annotations

import numpy as np

from . import load_incentives as incentives

g = incentives.g
MODES = ("plain", "informed")
ROLES = ("reply", "floor")
SEEDS = (2731503, 2731504, 2731505)
PENALTY = 0.025
ADV = 0.05
N = g.ACTIONS


def check(cfg):
    if (
        tuple(cfg["seeds"]) != SEEDS
        or tuple(cfg["branches"]) != ROLES
        or cfg["epochs"] != 6
        or cfg["batch"] != 16
        or cfg["designer_kl"] != PENALTY
        or cfg["tester_kl"] != ADV
        or cfg["payoff_divisor"] != g.SCALE
        or g.SCALE * ADV != incentives.TEMPERATURE
        or any(set(cfg[k]) != set(MODES) for k in ("tokens", "earlier"))
    ):
        raise ValueError("Different conditional objective")


def evaluate(actual, incumbent, logits, anchor, role):
    """Independently subtract the reference, then average each possible signed bonus."""
    if (
        role not in ROLES
        or logits.shape != (len(incumbent), N)
        or any(
            v.shape != logits.shape or v.dtype != np.float64 or not np.isfinite(v).all()
            for v in (logits, anchor)
        )
    ):
        raise ValueError("Wrong designer input")
    gain, bonus = incentives.graded(actual, incumbent, g.c.DENOM)
    lp = incentives.logp(logits)
    p = np.exp(lp)
    kl = np.sum(p * (lp - incentives.logp(anchor)), axis=1)
    guaranteed = (p * gain).sum(1) / g.SCALE
    cost = np.zeros_like(guaranteed)
    reward = guaranteed.copy()
    if role == "reply":
        mean = np.einsum("ij,ijk->ik", p, bonus)
        q = incentives.response(mean)
        cost = (np.exp(q) * (q + np.log(8))).sum(1)
        reward += (np.exp(q) * mean).sum(1) / g.SCALE
    return dict(
        loss=-reward - ADV * cost + PENALTY * kl,
        reward=reward,
        guaranteed=guaranteed,
        kl=kl,
        tester_kl=cost,
    )
