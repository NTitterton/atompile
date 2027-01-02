"""Reconstruct both role losses and all digit derivatives from integer rewards."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import brake_review as reference
from . import reward_steps as r

p = r.p
FIT = Path("reports/reward-fit.json")
DIMS = reference.COLS
UPDATES = r.N // p.GROUP * r.EPOCHS
TRACES = UPDATES * p.GROUP * len(r.LAYERS) * len(p.SEEDS)
VERSION = "reward-fit-1"


def replay(values, z, neutral, anchor, known, cfg, mode):
    """Differentiate each policy with the opposing distribution held constant."""
    if (
        mode not in ("fixed", "league")
        or values.shape != (p.GROUP, 16, 16)
        or values.dtype != np.int64
        or values.min() < 0
        or values.max() > r.SCALE
        or any(
            t.shape != (p.GROUP, DIMS) or not np.isfinite(t).all()
            for t in (z, neutral, anchor, known)
        )
    ):
        raise ValueError("Invalid game batch or rewards")
    u, v = reference.policies(z, neutral)
    a, b = reference.policies(anchor, known)
    distribution = np.exp(u), np.exp(v)
    others = distribution if mode == "league" else (np.exp(a), np.exp(b))
    weights = cfg["designer_live"], cfg["inspector_live"]
    q = (1 - weights[0]) / 16 + weights[0] * others[1]
    x = (1 - weights[1]) / 16 + weights[1] * others[0]
    rewards = values / r.SCALE
    regret = (values.max(axis=1, keepdims=True) - values) / r.SCALE
    designer = (rewards * q[:, None, :]).sum(2)
    inspector = (regret * x[:, :, None]).sum(1)

    def role(policy, delta, per_action, regularizer):
        kl = np.sum(policy * delta, axis=1)
        return_ = (policy * per_action).sum(axis=1)
        cost = regularizer * kl - return_
        advantage = regularizer * delta - per_action - cost[:, None]
        grad = advantage * policy * (cfg["multiplier"] / p.GROUP)
        return cfg["multiplier"] * cost, return_, kl, grad

    ds, work, dk, gd = role(distribution[0], u - a, designer, cfg["designer_kl"])
    ins, earned, ik, gi = role(distribution[1], v - b, inspector, cfg["tester_kl"])
    all_work = np.sum(distribution[0] * rewards.mean(2), axis=1)
    metrics = np.column_stack((ds, ins, all_work, work, earned, inspector.max(1), dk, ik))
    gap = np.hstack([gd, gi])
    digit = np.empty((p.GROUP, DIMS), np.float32)
    digit[:, 0::2] = -gap
    digit[:, 1::2] = gap
    if not np.isfinite(metrics).all() or not np.isfinite(digit).all():
        raise ValueError("Unbounded metrics")
    return metrics, digit
