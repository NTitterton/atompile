"""Diagnose the distribution of one-tooth gains on shared test installations."""

from __future__ import annotations

import math

import numpy as np

from . import one_tooth_scores as s
from . import repair_effects as training

q = s.q


def grouped(delta, overlap):
    """Keep the full set of sites even if some probe intersections are absent."""
    if delta.dtype != np.int64 or delta.shape != (3, s.N):
        raise ValueError("Expected three complete seed vectors")
    allowed = (0, 2, 4, 49)
    if len(overlap) != s.N or not all(type(x) is int and x in allowed for x in overlap):
        raise ValueError("Invalid observation counts")
    net = delta.sum(0).tolist()
    scale = 3 * s.SCALE

    def partition(ids):
        values = [net[i] for i in ids]
        return dict(
            questions=len(values),
            mean=(sum(values) / (len(values) * scale)) if values else None,
            better=sum(x < 0 for x in values),
            worse=sum(x > 0 for x in values),
            equal=values.count(0),
        )

    sites = []
    total = sum(net)
    for j, (span, axial, register) in enumerate(q.LOCATIONS):
        start = j * q.BANDS
        rows = range(start, start + q.BANDS)
        if any(
            (q.TEST[i].span, q.TEST[i].axial, q.TEST[i].register) != (span, axial, register)
            for i in rows
        ):
            raise ValueError("Inconsistent ordering")
        sites.append(
            dict(
                site=j,
                start=start,
                span=span,
                axial=axial,
                register=register,
                **partition(rows),
                remaining=(total - sum(net[start : start + q.BANDS])) / ((s.N - q.BANDS) * scale),
            )
        )
    return dict(
        sites=sites,
        overlap={str(k): partition(i for i, x in enumerate(overlap) if x == k) for k in allowed},
        omit_offset=[
            (total - sum(net[i : i + 8 * q.BANDS])) / ((s.N - 8 * q.BANDS) * scale)
            for i in range(0, s.N, 8 * q.BANDS)
        ],
    )


def study(costs, picks, reference):
    """Count each band once, then check the groups against the primary endpoint."""
    if costs.shape != (s.N, 49, 8):
        raise ValueError("Expected all measured candidate costs")
    s.g.candidates(costs, 2)
    acts = {k: s.vector(v, 49) for k, v in picks["actions"].items()}
    idx = np.arange(s.N)
    peak = costs.max(2)
    baseline = acts["additive"]
    base = peak[idx, baseline]
    results = {}
    for label, keys in s.GROUPS.items():
        ids = np.stack([acts[key] for key in keys])
        result = training.effects(costs, baseline, ids, 2, q.BANDS)
        diff = peak[idx, ids] - base
        groups = grouped(diff, picks["overlap"])
        stats = result["paired"]
        if stats["site_mean"] != [row["mean"] for row in groups["sites"]]:
            raise ValueError("Inconsistent grouping")
        if label == "guided/league" and (
            any(reference[k] != stats[k] for k in ("better", "equal", "worse"))
            or not math.isclose(reference["mean"], stats["mean"], rel_tol=0, abs_tol=1e-8)
        ):
            raise ValueError("Primary endpoint mismatch")
        results[label] = dict(**result, **groups)

    testers = {}
    for key in s.act.TESTERS:
        taken = costs[idx, acts[key.replace("tester-", "league-")]]
        hard = taken.max(1)
        choice = s.vector(picks["testers"][key], 8)

        def attack(ids, hard=hard, taken=taken):
            regret = hard - taken[idx, ids]
            return dict(exact=int((regret == 0).sum()), gap=float(regret.mean() / s.SCALE))

        testers[key] = dict(learned=attack(choice), negative=attack(7), positive=attack(6))

    return dict(relative_to_additive=results, hardest=training.loads(costs, 2), testers=testers)
