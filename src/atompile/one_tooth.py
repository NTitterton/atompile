"""One decision among 49 reconstructions of the independent gear.

The 49 *observed* drawings are centered on the original draft instead.
No revised costs enter the decoder.
"""

from __future__ import annotations

import numpy as np

from . import pattern_strategy as strategy
from . import tooth_combinations as q

c = q.c
MODES = ("plain", "guided")
BASELINES = ("keep", "additive", "nearest")
COUNT = 49
TEMP, FLOOR, SCALE = 150, -8, 500


def drawings(probe):
    """Keep, then each rank 1 through 3 on each tooth, in cyclic tooth order."""
    order = probe.order
    seq = np.tile(order[:, 0], (COUNT, 1))
    seq[1 + np.arange(48), np.repeat(q.INDEX, 3)] = order[:, 1:].ravel()
    return seq


def guess(probe, blocked):
    """Full precision before any clipping, with known global imbalance."""
    seq = drawings(probe)
    penalties = np.array([k in blocked for k in (seq @ q.WEIGHTS).tolist()])
    values = probe.add(seq) + probe.fine * penalties[:, None]
    return values, penalties


def prior(mode, estimated, phases):
    if (
        mode not in MODES
        or type(phases) is not int
        or phases not in (1, 2)
        or estimated.dtype != np.int64
        or estimated.ndim != 3
        or estimated.shape[1:] != (COUNT, 8)
    ):
        raise ValueError("Expected exact predictions at all 49 drawings")
    peak = estimated.max(axis=2)
    if np.any(peak < -15 * phases * c.ANGLES * c.MISS**2) or np.any(
        peak > 17 * phases * c.ANGLES * c.MISS**2
    ):
        raise ValueError("Impossible magnitude of additive estimates")
    gap = peak - peak.min(axis=1, keepdims=True)
    if mode == "plain":
        return np.zeros_like(gap, dtype=float)
    return np.maximum(-gap / (TEMP * phases * c.DENOM), FLOOR)


def logits(delta, offset):
    """Use the float32 residuals as recorded. Difference and add in double."""
    n = len(delta)
    if (
        delta.shape != (n, 64)
        or offset.shape != (n, COUNT)
        or not np.isfinite(delta).all()
        or not np.isfinite(offset).all()
    ):
        raise ValueError("Invalid repair scores")
    x = delta.astype(np.float64).reshape(n, 16, 4)
    z = np.asarray(offset, dtype=np.float64).copy()
    z[:, 1:] += (x[:, :, 1:] - x[:, :, :1]).reshape(n, 48)
    return z


def candidates(values, phases):
    if (
        type(phases) is not int
        or phases not in (1, 2)
        or values.ndim != 3
        or values.shape[1:] != (COUNT, 8)
        or values.dtype != np.int64
        or np.any(values < 0)
        or np.any(values > 2 * phases * c.ANGLES * c.MISS**2)
    ):
        raise ValueError("Invalid measured responses")
    return values.max(2).argmin(1)


def signed_rows(table, seq, band):
    """Gather exact angular readings by variable-length scope, without windows."""
    start = 2 * q.game.integer(band, table.ticks.shape[1] // 2 - 3)
    if (
        seq.shape != (COUNT, 16)
        or seq.dtype.kind not in "iu"
        or np.any(seq < 0)
        or np.any(seq >= 4)
    ):
        raise ValueError("Invalid repair words")
    keys = np.zeros((COUNT, c.ANGLES), dtype=np.int64)
    start_row = 0
    for j, scope in enumerate(table.sites):
        for i in scope:
            keys[:, j] *= 4
            keys[:, j] += seq[:, i].astype(np.int64)
        keys[:, j] += start_row
        start_row += 4 ** len(scope)
    if start_row != len(table.ticks):
        raise ValueError("Incomplete angular table")
    return table.ticks[keys, start : start + 8]


def response(probe, blocked, tables, band, windows):
    """Return measurements and diagnostics, requiring agreement for every action."""
    if (
        len(tables) != probe.phases
        or len(windows) != probe.phases
        or not all(len(x) == tables[0].ticks.shape[1] for x in windows)
    ):
        raise ValueError("Wrong number of angular phases or loads")
    seq = drawings(probe)
    terms = sum(c.band(x, band) for x in windows)
    if not np.array_equal(q.Feedback.measure(probe.draft, terms, probe.phases).costs, probe.costs):
        raise ValueError("Different draft or revealed readings")
    estimates, illegal = guess(probe, blocked)
    expected = q.observed(terms, seq)
    ticks = np.concatenate([signed_rows(t, seq, band) for t in tables], axis=1)
    exact = c.square(ticks).sum(axis=1)
    if not np.array_equal(expected, exact):
        raise ValueError("Window totals disagree with signed readings")
    measured = exact + probe.fine * illegal[:, None]
    missed = ticks < -c.MAX
    clipped = (np.abs(ticks.astype(np.int64)) > c.CLIP) & ~missed
    return estimates, measured, illegal, missed.sum(1), clipped.sum(1)


def loss_terms(actual, targets, anchor, scores, opponent, offset, cfg):
    """Independent NumPy objectives for the CPU replay of all training steps."""
    z = logits(scores, offset)
    lp = strategy.logp(z)
    if anchor is None:
        return dict(loss=-lp[np.arange(len(lp)), targets])
    ref = strategy.logp(logits(anchor, offset))
    lq = strategy.logp(np.zeros((len(scores), 8)) if opponent is None else opponent)
    kl = (np.exp(lp) * (lp - ref)).sum(axis=1)
    pressure = (np.exp(lq) * (lq + np.log(8))).sum(axis=1)
    payoff = (
        actual + actual.max(axis=2, keepdims=True) - 2 * actual[:, :1].max(axis=2, keepdims=True)
    ) / (2 * c.DENOM * SCALE)
    cost = np.einsum("ij,ijk,ik->i", np.exp(lp), payoff, np.exp(lq))
    result = dict(loss=cost + cfg["designer_kl"] * kl, reward=-cost, kl=kl)
    if opponent is not None:
        result.update(tester_loss=-cost + cfg["tester_kl"] * pressure, tester_kl=pressure)
    return result


def summary(actions, costs, phases):
    target = candidates(costs, phases)
    if (
        actions.shape != target.shape
        or not len(actions)
        or actions.dtype.kind not in "iu"
        or np.any(actions < 0)
        or np.any(actions >= COUNT)
    ):
        raise ValueError("One valid action per request is required")
    idx = np.arange(len(target))
    assigned = costs[idx, actions]
    best = costs[idx, target].max(1)
    peak = assigned.max(1)
    changes = peak - costs[:, 0].max(1)
    denom = phases * c.DENOM
    return dict(
        questions=len(actions),
        held=int((actions == 0).sum()),
        improved=int((changes < 0).sum()),
        worse=int((changes > 0).sum()),
        equal=int((changes == 0).sum()),
        exact=int((actions == target).sum()),
        optimal=int((peak == best).sum()),
        worst=float(peak.mean() / denom),
        mean=float(assigned.mean() / denom),
        gap=float((peak - best).mean() / denom),
        change=float(changes.mean() / denom),
        frequency=np.bincount(actions.astype(np.int64), minlength=COUNT).tolist(),
    )
