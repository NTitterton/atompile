"""Qualify exact physical drawings on independent static and paired drive trials."""

from __future__ import annotations

from . import crossed_scores as comparisons
from . import trim_service as grid


def services(cases):
    grid.launches.matched(cases)
    return {d: grid.motion.describe(grid.motion.service(cases, d)) for d in grid.SERVICES}


def top(rows, mode, limit):
    names = sorted(
        k
        for k, q in rows.items()
        if (limit is None or q["mass_mDa"] <= limit) and q["services"][mode]["qualifies"]
    )
    light = min((rows[k]["mass_mDa"] for k in names), default=None)
    torque = {k: rows[k]["services"][mode]["guaranteed_pN_nm"] for k in names}
    highest = max(torque.values(), default=None)
    return dict(
        limit_mDa=limit,
        qualified=names,
        lightest_mDa=light,
        lightest=[k for k in names if rows[k]["mass_mDa"] == light],
        peak_floor_pN_nm=highest,
        best=[k for k in names if torque[k] == highest],
    )


def grade(plan, loads, original, fresh):
    report = grid.grade(plan["profiles"], plan["controls"], loads["results"])
    names = report["drive"]
    refs = plan["controls"]["parents"]
    if (
        loads["decision"] != report
        or sorted(fresh) != names
        or set(original) != set(grid.parents.NAMES)
        or set(refs) != set(original)
        or set(original) & set(fresh)
    ):
        raise ValueError("Need the original drawings and exactly the selected trims")
    rows = {}
    for name, cases in original.items():
        r = refs[name]
        if type(r["passes"]) is not int or r["compliant"] is not (r["passes"] == 8):
            raise ValueError("Different parent score")
        rows[name] = comparisons.row(r["mass_mDa"], r["passes"], services(cases))
    pairs = {}
    for name in names:
        q = loads["results"][name]
        rows[name] = comparisons.row(q["mass_mDa"], q["successes"], services(fresh[name]))
        pairs[name] = {k: comparisons.compare(original[k], fresh[name]) for k in grid.CONTROLS}
    groups = {}
    for label, members in (("original", original), ("trimmed", fresh), ("pooled", rows)):
        group = {k: rows[k] for k in members}
        groups[label] = {
            mode: {
                budget: top(group, mode, value)
                for budget, value in {"all": None, **grid.LIMITS}.items()
            }
            for mode in grid.SERVICES
        }
    primary = rows[grid.PRIMARY]
    return dict(
        primary=grid.PRIMARY,
        static=report["passes"],
        qualifies={m: q["qualifies"] for m, q in primary["services"].items()},
        selected=names,
        drawings=rows,
        comparisons=pairs,
        budgets=groups,
    )
