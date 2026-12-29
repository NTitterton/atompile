"""Sensitivity of within-path edit effects to the initial relaxation.

Compare an edited gear only to the corresponding unedited gear under the
same route to zero. The reference path is always the direct relaxation.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import sector_flex as score


def drift(direct, restarted):
    """Parts per million, one shape and arc across the two relaxation paths."""
    for r in (direct, restarted):
        if r["status"] not in ("resolved", "unresolved", "damaged", "incomplete"):
            raise ValueError("Unknown status")
    if not direct["status"] == restarted["status"] == "resolved":
        return None
    result = {}
    for t in map(str, score.LEVELS):
        a, b = (x["pairs"][t]["secant_pN_nm"] for x in (direct, restarted))
        if not all(score.real(x) and x > 0 for x in (a, b)):
            raise ValueError("Nonpositive slope")
        value = 1e6 * (b / a - 1)
        if not score.real(value):
            raise ValueError("Unbounded change")
        result[t] = value
    return result


def pair(before, after, estimate):
    if len(before) != 2 or len(after) != 2:
        raise ValueError("Expected parent and edit")
    u, v = (drift(a, b) for a, b in zip(before, after, strict=True))
    original = score.compare(*before, estimate)
    again = score.compare(*after, estimate)
    delta = None
    if u is not None and v is not None:
        delta = {}
        for t in map(str, score.LEVELS):
            delta[t] = again["ppm"][t] - original["ppm"][t]
            identity = (1e6 + original["ppm"][t]) * (v[t] - u[t]) / (1e6 + u[t])
            if not score.real(delta[t]) or abs(identity - delta[t]) > 1e-6:
                raise ValueError("Inconsistent ratio of slopes")
    return dict(
        direct=original,
        restarted=again,
        parent_drift_ppm=u,
        edit_drift_ppm=v,
        change_in_effect_ppm=delta,
    )


def summarize(cases):
    if len(cases) != 12:
        raise ValueError("Need twelve matched comparisons")
    counts = Counter()
    valid = []
    for row in cases:
        a, b = (row[k]["grade"] for k in ("direct", "restarted"))
        permitted = ("passed", "missed", "mixed", "unavailable")
        if a not in permitted or b not in permitted:
            raise ValueError("Unknown outcome")
        ok = "unavailable" not in (a, b)
        if ok != (row["change_in_effect_ppm"] is not None):
            raise ValueError("Mismatched sensitivity status")
        counts[(a, b)] += 1
        if ok:
            valid.append(row)
    stats = {}
    if valid:
        for load in map(str, score.LEVELS):
            cols = ["parent_drift_ppm", "edit_drift_ppm", "change_in_effect_ppm"]
            table = np.array([[q[k][load] for k in cols] for q in valid])
            if table.dtype.kind not in "iuf" or not np.isfinite(table).all():
                raise ValueError("Nonfinite changes")
            paired = np.abs(table[:, 2])
            individual = np.abs(table[:, :2]).mean(1)
            stats[load] = dict(
                mean_abs_parent_ppm=float(np.abs(table[:, 0]).mean()),
                mean_abs_edit_ppm=float(np.abs(table[:, 1]).mean()),
                mean_abs_individual_ppm=float(individual.mean()),
                mean_abs_effect_change_ppm=float(paired.mean()),
                median_abs_effect_change_ppm=float(np.median(paired)),
                maximum_abs_effect_change_ppm=float(paired.max()),
                paired_closer=int((paired < individual).sum()),
                shift_at_least_target=int((paired >= score.TARGET).sum()),
            )
    transitions = {a + "." + b: n for (a, b), n in sorted(counts.items())}
    return dict(
        attempts=len(cases),
        resolved=len(valid),
        unavailable=len(cases) - len(valid),
        pass_both=counts[("passed", "passed")],
        into_pass=sum(counts[(k, "passed")] for k in ("missed", "mixed")),
        out_of_pass=sum(counts[("passed", k)] for k in ("missed", "mixed")),
        same_grade=sum(counts[(k, k)] for k in ("passed", "missed", "mixed")),
        transitions=transitions,
        drift=stats,
    )
