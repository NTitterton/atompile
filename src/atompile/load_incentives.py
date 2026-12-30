"""Exact best responses to a fixed Pair Trial mixed strategy, in physical cost units."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import feedback_tables as tables

g, m = tables.g, tables.m
logp = m.a.logp
# The training objective is divided by SCALE. Return to (pN nm)^2 throughout.
TEMPERATURE = 0.05 * g.SCALE


def graded(actual, baseline, denom):
    """Separate the part of the payoff that no opponent can change."""
    if (
        type(denom) is not int
        or denom not in (g.c.DENOM, 2 * g.c.DENOM)
        or actual.ndim != 3
        or not 1 <= len(actual) <= 1024
        or actual.shape[1:] != (g.ACTIONS, 8)
        or baseline.shape != (len(actual),)
        or any(
            x.dtype != np.int64 or x.min() < 0 or x.max() > 2 * g.c.MISS**2 * g.c.ANGLES * 2
            for x in (actual, baseline)
        )
    ):
        raise ValueError("Expected measured nonnegative signed costs for all actions")
    peak = actual.max(2)
    gain = np.maximum(0, baseline[:, None] - peak)
    twice = np.minimum(gain[:, :, None], peak[:, :, None] - actual)
    if not np.array_equal(2 * gain[:, :, None] + twice, g.gains(actual, baseline)):
        raise ValueError("Training payoff and load bonus disagree")
    return gain / denom, twice / (2 * denom)


def game(rounds):
    """Work in the exact conditional action order used by the designer."""
    if not rounds or len(rounds) > 1024:
        raise ValueError("Need one or more games")
    probes = [r.probe for r in rounds]
    phases = probes[0].phases
    actual = []
    starting = []
    peaks = []
    for i, r in enumerate(rounds):
        if r.index != i or r.probe.phases != phases:
            raise ValueError("Changed test order or angular resolution")
        idx = g.KNOWN + g.order(r.probe)[1]
        y, illegal = r.outcomes[:2]
        actual.append(y[idx])
        starting.append(y[r.incumbent])
        words = g.catalog(r.probe.draft)[idx]
        proxy = r.probe.add(words) + r.probe.fine * illegal[idx, None]
        peaks.append(proxy.max(1))
    start = np.stack(starting)
    gain, extra = graded(np.stack(actual), start.max(1), probes[0].denom)
    return g.prior(np.stack(peaks), phases), gain, extra, start.argmax(1)


def response(extra):
    """Minimize dot(q,extra)+T*KL(q||uniform) separately along each row."""
    if (
        extra.ndim != 2
        or extra.shape[1] != 8
        or not len(extra)
        or extra.dtype != np.float64
        or not np.isfinite(extra).all()
        or extra.min() < 0
    ):
        raise ValueError("Need one nonnegative conditional payoff per load")
    lp = logp(-extra / TEMPERATURE)
    d = extra + TEMPERATURE * (lp + np.log(8.0))
    if np.max(np.ptp(d, axis=1)) > 2e-7:
        raise ValueError("Best response does not satisfy stationarity")
    return lp


def audit(extra, tester, incumbent, groups):
    """Test what a policy learns over a shared distribution and over swapped requests."""
    best = response(extra)
    n = len(extra)
    if (
        n < 2
        or len(groups) != n
        or tester.shape != extra.shape
        or tester.dtype != np.float64
        or not np.isfinite(tester).all()
        or incumbent.shape != (n,)
        or incumbent.dtype.kind != "i"
        or incumbent.min() < 0
        or incumbent.max() > 7
    ):
        raise ValueError("Wrong interventions or opponent")
    lp = logp(tester)
    constant = response(extra.mean(0, keepdims=True))
    learned = np.exp(lp)
    ids = np.arange(n)
    floor = extra.min(1)
    summary = {}
    for name, raw in (
        ("best", best),
        ("uniform", np.zeros_like(lp) - np.log(8)),
        ("constant", constant),
        ("learned", lp),
    ):
        q = np.exp(raw)
        paid = (q * extra).sum(1)
        charge = TEMPERATURE * (q * (raw + np.log(8))).sum(1)
        objective = paid + charge
        distance = TEMPERATURE * (q * (raw - best)).sum(1)
        if name == "best":
            minimum = objective
        if np.any(distance < -1e-8) or np.max(np.abs((objective - minimum) - distance)) > 2e-7:
            raise ValueError("Wrong regularized optimum")
        summary[name] = dict(
            excess=float(paid.mean()),
            penalty=float(charge.mean()),
            objective=float(objective.mean()),
            gap=float(distance.mean()),
            mean_probability=q.mean(0).tolist(),
        )
    true_cost = (extra * learned).sum(1)

    def reassigned(items):
        grouped = defaultdict(list)
        for i, k in enumerate(items):
            grouped[k].append(i)
        other = np.empty_like(learned)
        for indices in grouped.values():
            if len(indices) < 2:
                raise ValueError("A permutation group lacks a partner")
            pool = learned[indices]
            other[indices] = (pool.sum(0, keepdims=True) - pool) / (len(indices) - 1)
        if not np.allclose(other.sum(0), learned.sum(0), rtol=1e-12, atol=1e-11):
            raise ValueError("Marginal probabilities changed")
        return float(((extra * other).sum(1) - true_cost).mean())

    hard = {}
    for policy, choice in (
        ("best", extra.argmin(1)),
        ("learned", lp.argmax(1)),
        ("incumbent", incumbent),
        ("seven", np.full(n, 7)),
        ("constant", np.full(n, int(constant.argmax()))),
    ):
        value = extra[ids, choice]
        hard[policy] = dict(
            excess=float(value.mean()),
            gap=float((value - floor).mean()),
            hits=int(np.count_nonzero(value == floor)),
            frequency=np.bincount(choice, minlength=8).tolist(),
        )
    return dict(
        rows=n,
        flat=int(np.count_nonzero(np.ptp(extra, axis=1) == 0)),
        mixed=summary,
        hard=hard,
        gain_vs_constant=summary["constant"]["objective"] - summary["learned"]["objective"],
        benefit_over_swap=dict(
            all=reassigned([None] * n), same_register_and_band=reassigned(groups)
        ),
    )


def paired(base, designer, tester, game_data, groups):
    offset, gain, bonus, chosen = game_data
    n = len(offset)
    for a, width in ((base, 440), (designer, 432), (tester, 8)):
        if a.shape != (n, width) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Missing output scores")
    with np.errstate(over="raise", invalid="raise"):
        p = np.exp(logp(offset + (designer - base[:, :432])))
        delta = (tester - base[:, 432:]).astype(np.float64)
    cash = (p * gain).sum(1)
    pay = np.einsum("ij,ijk->ik", p, bonus)
    if np.any(pay > 0.5 * cash[:, None] + 1e-8):
        raise ValueError("Unattainable tester reward")
    return dict(expected_gain=float(cash.mean()), **audit(pay, delta, chosen, groups))
