"""Separate how often one revision helps from how much it helps.

Count a request once after averaging its three seed costs. Nearby load
bands at one placement share readings and are not independent draws.
"""

from __future__ import annotations

import math
import statistics

import numpy as np

from . import one_tooth as game


def describe(delta, phases, bands):
    """Use exact integer sums for signs and order before scaling."""
    if (
        type(phases) is not int
        or phases not in (1, 2)
        or type(bands) is not int
        or bands < 1
        or delta.ndim != 2
        or delta.shape[0] not in (1, 3)
        or delta.shape[1] < 2 * bands
        or delta.shape[1] % bands
        or delta.dtype != np.int64
        or np.any(delta > 2 * phases * game.c.ANGLES * game.c.MISS**2)
        or np.any(delta < -2 * phases * game.c.ANGLES * game.c.MISS**2)
    ):
        raise ValueError("Expected paired costs in complete groups")
    scale = phases * game.c.DENOM * len(delta)
    totals = delta.sum(0).tolist()
    values = [x / scale for x in totals]
    n = len(values)
    order = sorted(range(n), key=totals.__getitem__)
    positive = [v for v in values if v > 0]
    negative = [-v for v in values if v < 0]
    groups = [sum(totals[j : j + bands]) for j in range(0, n, bands)]
    top = min(groups)
    remaining = (sum(totals) - top) / ((n - bands) * scale)
    running = sum(totals)
    needed = 0
    while running < 0 and needed < n:
        running -= totals[order[needed]]
        needed += 1
    # Retain at least one question. A negative mean cannot turn nonnegative
    # through trimming if every request is strictly better.
    return dict(
        questions=n,
        better=len(negative),
        equal=totals.count(0),
        worse=len(positive),
        gain=statistics.fmean(negative) if negative else None,
        loss=statistics.fmean(positive) if positive else None,
        mean=math.fsum(values) / n,
        median=statistics.median(values),
        largest_gain_id=order[0] if negative else None,
        largest_gain=max(negative, default=None),
        largest_loss_id=order[-1] if positive else None,
        largest_loss=max(positive, default=None),
        omit_favorable_questions=needed if needed < n else None,
        sites=len(groups),
        site_better=sum(v < 0 for v in groups),
        site_worse=sum(v > 0 for v in groups),
        site_mean=[v / (bands * scale) for v in groups],
        omit_best_site=remaining,
    )


def effects(costs, baseline, treated, phases, bands):
    if (
        costs.ndim != 3
        or costs.shape[1:] != (49, 8)
        or costs.dtype != np.int64
        or baseline.shape != (len(costs),)
        or treated.shape != (3, len(costs))
        or any(
            x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= 49)
            for x in (baseline, treated)
        )
    ):
        raise ValueError("Expected three policies, one baseline and all actions")
    game.candidates(costs, phases)
    ids = np.arange(len(costs))
    peak = costs.max(2)
    first = peak[ids, baseline]
    others = peak[ids, treated]
    keep = peak[:, 0]
    delta = others - first
    counts = {
        str(seed): dict(
            **describe(row[None], phases, bands),
            changed=int((act != baseline).sum()),
            rescued=int(((first > keep) & (v <= keep)).sum()),
            introduced=int(((first <= keep) & (v > keep)).sum()),
            hardest=np.bincount(costs[ids, act].argmax(1), minlength=8).tolist(),
        )
        for seed, row, act, v in zip(game.q.game.SEEDS, delta, treated, others, strict=True)
    }
    return dict(paired=describe(delta, phases, bands), seeds=counts)


def loads(costs, phases):
    game.candidates(costs, phases)
    high = costs.max(2, keepdims=True)
    return dict(
        answers=int(high.size),
        ties=int(((costs == high).sum(2) > 1).sum()),
        frequency=np.bincount(costs.argmax(2).ravel(), minlength=8).tolist(),
    )
