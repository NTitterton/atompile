"""Evaluate independently proposed regular and free cuts on four loading axes."""

from __future__ import annotations

import math

from . import opposed_loads as op

TARGETS = (2, 4, 6, 8, 10)
METHODS = ("ring", "free")
REFERENCE = 136335168


def stiffness(v):
    if len(v) != 4 or not all(type(k) in (int, float) and math.isfinite(k) and k > 0 for k in v):
        raise ValueError("Expected four positive spring stiffnesses")
    return min(v)


def verify(plan):
    roster = plan["roster"]
    slots = plan["slots"]
    if (
        not roster
        or set(slots) != set(METHODS)
        or set(plan["nominees"]) != set(roster)
        or set(plan["rotated_A2"]) != set(roster)
    ):
        raise ValueError("Incomplete drawing list")
    seen = set()
    for method in METHODS:
        if set(slots[method]) != set(map(str, TARGETS)):
            raise ValueError("Missing target")
        last = math.inf
        for target in TARGETS:
            spot = slots[method][str(target)]
            if spot is None:
                last = 0
                continue
            tag = spot["tag"]
            if tag not in roster:
                raise ValueError("Unexpected nominee")
            drawing = roster[tag]
            row = plan["nominees"][tag]
            if (
                drawing["mass_mDa"] != row["mass_mDa"]
                or row["carbon_sha256"] != tag
                or type(row["mass_mDa"]) is not int
                or row["mass_mDa"] <= 0
                or 100 * row["mass_mDa"] > (100 - target) * REFERENCE
            ):
                raise ValueError("Invalid nominee mass or drawing")
            if (now := stiffness(row["k_A2"])) > last:
                raise ValueError("Inconsistent nested selection")
            stiffness(plan["rotated_A2"][tag])
            last = now
            seen.add(tag)
    if seen != set(roster):
        raise ValueError("Extra or missing drawing")


def best(ids, scores):
    good = [k for k in sorted(set(ids)) if scores[k]["main"]["passed"]]
    floor = min((scores[k]["mass_mDa"] for k in good), default=None)
    return dict(
        unique=len(set(ids)),
        successes=len(good),
        lightest=[k for k in good if scores[k]["mass_mDa"] == floor],
        mass_mDa=floor,
        saving_percent=(100 * (REFERENCE - floor) / REFERENCE) if good else None,
    )


def display(plan, scores, tag):
    m = scores[tag]
    axis = m["main"]
    one = m["layouts"]["spread"]
    return dict(
        tag=tag,
        mass_mDa=m["mass_mDa"],
        spring_A2=stiffness(plan["nominees"][tag]["k_A2"]),
        shifted_A2=stiffness(plan["rotated_A2"][tag]),
        minimum_mdeg=axis["minimum_mdeg"] if axis["valid"] == 8 else None,
        maximum_mdeg=axis["worst_mdeg"],
        spread_mdeg=one["worst_mdeg"],
        returned=axis["returns"],
        directions=axis["successes"],
        axes=m["passing_pairs"],
        passed=axis["passed"],
    )


def compare(regular, free):
    if regular is None or free is None:
        return None

    def diff(key):
        if regular[key] is None or free[key] is None:
            return None
        return free[key] - regular[key]

    return dict(
        same=regular["tag"] == free["tag"],
        mass_mDa=diff("mass_mDa"),
        spring_A2=diff("spring_A2"),
        shifted_A2=diff("shifted_A2"),
        displacement_mdeg=diff("maximum_mdeg"),
        both=regular["passed"] and free["passed"],
        successes=diff("directions"),
    )


def report(plan, entries, fields, limits):
    verify(plan)
    raw = op.score(plan["roster"], entries, fields, limits)
    card = {}
    for method in METHODS:
        rows = {}
        used = []
        for goal in TARGETS:
            slot = plan["slots"][method][str(goal)]
            if slot is None:
                rows[str(goal)] = None
                continue
            tag = slot["tag"]
            used.append(tag)
            rows[str(goal)] = display(plan, raw["gears"], tag)
        card[method] = dict(**best(used, raw["gears"]), nominees=rows)
    comparisons = {
        str(g): compare(*(card[m]["nominees"][str(g)] for m in METHODS)) for g in TARGETS
    }
    return dict(methods=card, free_minus_ring=comparisons, **raw)
