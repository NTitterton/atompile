"""Compare five-call search policies on the same conversations and cost budget."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from nanollm.posttrain.controls import max_pmf


@dataclass(frozen=True)
class Curve:
    utility: np.ndarray
    visited: np.ndarray
    returned: np.ndarray


def score_moves(utility, valid, moves):
    """An admissible attempt can have lower utility than the design sent back."""
    utility = np.asarray(utility, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    picks = np.asarray(moves)
    if (
        utility.ndim != 1
        or utility.shape != valid.shape
        or not np.isfinite(utility).all()
        or picks.ndim != 1
        or not len(picks)
        or not np.issubdtype(picks.dtype, np.integer)
        or min(picks) < 0
        or max(picks) >= len(valid)
        or len(set(moves)) != len(moves)
    ):
        raise ValueError("Missing, repeated or illegal program")
    reward = utility[picks]
    best = np.maximum.accumulate(reward)
    # The public Episode retains the first of several tied moves.
    leader = np.maximum.accumulate(
        np.where(reward > np.r_[-np.inf, best[:-1]], np.arange(len(reward)), 0)
    )
    ok = valid[picks]
    return Curve(best, np.maximum.accumulate(ok), ok[leader])


def chance(utility, valid, budget, opening=None):
    """Exact uniform search without replacement, optionally including a specified first move."""
    u = np.asarray(utility, dtype=float)
    v = np.asarray(valid, dtype=bool)
    if (
        u.ndim != 1
        or u.shape != v.shape
        or not np.isfinite(u).all()
        or not 1 <= budget <= len(u)
        or (opening is not None and not 0 <= opening < len(u))
    ):
        raise ValueError("Invalid baseline")
    curve = []
    if opening is not None:
        first = u[opening]
        passed = v[opening]
        u, v = np.delete(u, opening), np.delete(v, opening)
        curve.append((first, passed, passed))
    unique, inv, counts = np.unique(u, return_inverse=True, return_counts=True)
    # Conditional on the maximum, all ties in a uniformly ordered sample are
    # equally likely to appear first. An imposed opening wins ties against them.
    sorted_u = np.repeat(unique, counts)
    share = np.repeat(np.bincount(inv, weights=v.astype(float)) / counts, counts)
    if opening is not None:
        share[sorted_u <= first] = passed
        sorted_u = np.maximum(sorted_u, first)
    n = len(u)
    for k in range(1, budget + 1 - len(curve)):
        p = max_pmf(n, k)
        found = (
            1.0
            if opening is not None and passed
            else 1 - math.comb(n - int(v.sum()), k) / math.comb(n, k)
        )
        curve.append((p @ sorted_u, found, p @ share))
    return Curve(*np.asarray(curve).T)


def summary(curves, weights, solvable):
    """Keep failures and impossible briefs in every unconditional average."""
    weights = np.asarray(weights, dtype=float)
    solvable = np.asarray(solvable, dtype=bool)
    if (
        len(curves) != len(weights)
        or len(curves) != len(solvable)
        or not len(curves)
        or np.min(weights) <= 0
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Unaligned benchmarks")
    weights = weights / weights.sum()

    def average(name):
        return weights @ np.stack([getattr(c, name) for c in curves])

    u = average("utility")
    seen = average("visited")
    output = average("returned")
    available = float(weights @ solvable)
    if (
        not np.isfinite([u, seen, output]).all()
        or (np.diff(u) < -1e-7).any()
        or (np.diff(seen) < -1e-7).any()
        or (output > seen + 1e-7).any()
        or (seen > available + 1e-7).any()
    ):
        raise ValueError("Invalid success or utility curve")
    return dict(
        count=len(curves),
        solvable=available,
        utility=u.tolist(),
        visited=seen.tolist(),
        returned=output.tolist(),
        area=float(u.mean()),
        returned_if_solvable=(output / available).tolist() if available else None,
    )


class Panel:
    """Schemes share exact simulator double-precision payoffs and the same row weights."""

    def __init__(self, pool, games):
        self.rows = pool.rows
        self.weight = pool.weight.double().numpy()
        self.games = list(games)
        self.tasks = defaultdict(list)
        self.groups = defaultdict(list)
        for i, (row, game) in enumerate(zip(self.rows, self.games, strict=True)):
            if row.actions != game.actions or row.answer != game.teacher:
                raise ValueError("Modified simulator")
            self.tasks[row.task].append(i)
            self.groups[row.task + "/" + row.group].append(i)
        self.data = [(g.robust, g.feasible.all(1)) for g in self.games]
        self.possible = np.asarray([y.any() for _, y in self.data])

    def statistics(self, curves, *, detail=False):
        def describe(idx):
            return summary([curves[i] for i in idx], self.weight[idx], self.possible[idx])

        record = describe(list(range(len(curves))))
        record["tasks"] = {k: describe(i) for k, i in self.tasks.items()}
        if detail:
            record["groups"] = {k: describe(i) for k, i in self.groups.items()}
        return record

    def policy(self, indices, **kwargs):
        curves = [score_moves(u, y, ids) for (u, y), ids in zip(self.data, indices, strict=True)]
        return self.statistics(curves, **kwargs)

    def baseline(self, budget, opening=None, **kwargs):
        if opening is not None and len(opening) != len(self.data):
            raise ValueError("Unmatched initial proposals")
        curves = [
            chance(u, y, budget, None if opening is None else int(opening[i]))
            for i, (u, y) in enumerate(self.data)
        ]
        return self.statistics(curves, **kwargs)
