"""Reconstruct the training objective and score gradients with NumPy on CPU.

These are the derivatives seen by the two Transformer players before
back-propagating through the final block. The per-step norm of each adapter
gradient is recorded separately, before clipping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import inspection_training as dev

p = dev.p
D, T = p.r.MOVES, p.r.N
COLS = D + T
LOSS = (
    "designer",
    "tester",
    "strict",
    "detected",
    "utility",
    "mixture",
    "designer_kl",
    "tester_kl",
)
ROLES = ("designer", "tester")


def parts(width):
    if width not in (D, T):
        raise ValueError("Unknown player width")
    return slice(0, D) if width == D else slice(D, None)


def softmax(z, valid=None):
    """Return log probabilities and masses. Fill both arrays with zero at masked entries."""
    masked = z if valid is None else np.where(valid, z, -np.inf)
    u = masked - masked.max(axis=-1, keepdims=True)
    e = np.exp(u)
    zsum = e.sum(-1, keepdims=True)
    log = u - np.log(zsum)
    return (log if valid is None else np.where(valid, log, 0.0)), e / zsum


def centered(x, legal):
    eligible = np.where(legal, x, 0.0)
    avg = eligible.sum(-1, keepdims=True) / legal.sum(-1, keepdims=True)
    return np.where(legal, eligible - avg, 0.0)


@dataclass(frozen=True)
class Policy:
    log: np.ndarray
    mass: np.ndarray
    correction: np.ndarray


def policy(raw, initial, prior, legal=None):
    """Subtract in native float32, then operate on differences in float64."""
    n, w = raw.shape
    if (
        n < 1
        or n > p.WIDTH
        or w not in (D, T)
        or raw.dtype != np.float32
        or initial.dtype != np.float32
        or initial.shape != raw.shape
        or prior.dtype != np.int64
        or not np.isfinite(raw).all()
        or not np.isfinite(initial).all()
    ):
        raise ValueError("Invalid player scores or priors")
    if w == T:
        if (
            legal is None
            or legal.shape != raw.shape
            or legal.dtype != bool
            or not legal.any(1).all()
            or prior.shape != (n, D, T)
        ):
            raise ValueError("Expected a passing set and substitution risks")
    else:
        if prior.shape != raw.shape or legal is not None:
            raise ValueError("Expected designer scores over legal edits only")
    diff = (raw - initial).astype(np.float64)
    delta = np.tanh(centered(diff, legal) if w == T else diff - diff.mean(1, keepdims=True))
    offset = 2.0 * prior / p.r.SCALE
    if w == D:
        log, prob = softmax(offset + delta)
    else:
        log, prob = softmax(offset + delta[:, None, :], legal[:, None, :])
    return Policy(log, prob, delta)


def policies(raw, initial, bank, idx):
    if raw.shape != initial.shape or raw.shape != (len(idx), COLS):
        raise ValueError("Need scores on all actions")
    valid = bank.observed[idx] > 0
    return (
        policy(raw[:, :D], initial[:, :D], bank.designer[idx]),
        policy(raw[:, D:], initial[:, D:], bank.tester[idx], valid),
    )


def deriv(prob, cost):
    return prob * (cost - (prob * cost).sum(-1, keepdims=True))


def cross(player, correct):
    total = correct.sum(-1, keepdims=True)
    target = correct / np.maximum(1, total)
    loss = -(target * player.log).sum(-1)
    return loss, player.mass * (total > 0) - target


def replay(bank, idx, raw, neutral, cfg, phase, *, anchors=None):
    """Differentiate the registered objectives without using an autodiff library."""
    if phase not in p.PHASES or (anchors is None) != (phase == "supervised"):
        raise ValueError("Missing or unexpected reference policies")
    n = len(idx)
    d, q = policies(raw, neutral, bank, idx)
    broken = bank.lost[idx]
    safe = bank.strict[idx]
    if (broken & (bank.observed[idx, None, :] == 0)).any():
        raise ValueError("A failed original start cannot regress")
    if anchors is None:
        a, b = d, q
    else:
        a, b = policies(*anchors, bank, idx)
    opp_d, opp_q = (a, b) if phase == "fixed" else (d, q)
    risk = (opp_q.mass * broken).sum(2)
    meet = (opp_d.mass + 1 / D) / 2
    strict = (d.mass * safe).sum(1)
    detected = (d.mass * risk).sum(1)
    utility = strict - 0.5 * detected
    mix_hit = (meet * (q.mass * broken).sum(2)).sum(1)
    drift = d.log - a.log
    drift_q = q.log - b.log
    kl = (d.mass * drift).sum(1)
    kl_q = (meet * (q.mass * drift_q).sum(2)).sum(1)
    if anchors is None:
        loss, gd = cross(d, bank.targets[idx])
        value, gq = cross(q, broken)
        value = value.mean(1)
        gq = gq.mean(1)
    else:
        c, h = cfg["designer_kl"], cfg["tester_kl"]
        loss = -utility + c * kl
        value = -mix_hit + h * kl_q
        gd = deriv(d.mass, 0.5 * risk - safe + c * drift)
        gq = (meet[:, :, None] * deriv(q.mass, h * drift_q - broken)).sum(1)
    gd *= 1.0 - d.correction**2
    gd -= gd.mean(1, keepdims=True)
    gq = centered(gq * (1.0 - q.correction**2), bank.observed[idx] > 0)
    metrics = np.column_stack((loss, value, strict, detected, utility, mix_hit, kl, kl_q))
    # Both objectives use the same mean over the actual batch.
    grads = np.column_stack((gd, gq)) / n
    if not np.isfinite(metrics).all() or not np.isfinite(grads).all():
        raise ValueError("Nonfinite replay")
    return metrics, grads.astype(np.float32)
