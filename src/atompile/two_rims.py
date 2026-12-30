"""Rank the same gear interiors on two outer diameters under two force prescriptions."""

from __future__ import annotations

import statistics
from collections import Counter

from . import force_choices as q

MASKS = (963, 975)
FIELDS = ("original", "morse")
STATES = q.r.STATES


def eligible(rows, keys):
    feasible = sorted(keys, key=lambda k: (rows[k]["mass_mDa"], k))
    mass = rows[feasible[0]]["mass_mDa"] if feasible else None
    return dict(
        qualifiers=feasible,
        minimum_mDa=mass,
        lightest=[k for k in feasible if rows[k]["mass_mDa"] == mass],
    )


def forecast(config, rules, rows, previous, results):
    """Use only larger AIREBO controls and the four previously resolved larger ratios."""
    baseline = results["drawings"]
    ratio = statistics.median(
        baseline["morse"][name]["peak_mdeg"] / baseline["original"][name]["peak_mdeg"]
        for name in rules["calibration"]
    )
    lo, hi = config["band_mdeg"]
    answers = {}
    for key, drawing in rows.items():
        name = drawing["body"]
        if name in rules["exposed"]:
            continue
        old = previous[name]["grade"]
        values = old["loaded_mdeg"]
        if old["status"] != "passed" or len(values) != 4:
            raise ValueError("Expected a known 963 pass")
        scaled = [v * ratio for v in values]
        answers[key] = dict(
            original=values, morse=scaled, joint=all(lo <= v <= hi for v in values + scaled)
        )
    return dict(ratio=ratio, answers=answers)


def joint(status):
    if any(s not in STATES for s in status) or len(status) != 2:
        raise ValueError("Expected two decisions")
    if "unresolved" in status:
        return "unresolved"
    return "failed" if "failed" in status else "passed"


def rank(rows, rules, predictions, outcomes, mask, *, balanced):
    names = [k for k, r in rows.items() if r["mask"] == mask and (not balanced or r["balanced"])]
    passed = [k for k in names if outcomes[k] == "passed"]
    ring = f"{mask}.ring"
    reference = rows[ring]["mass_mDa"]
    available = {
        str(level): eligible(
            rows,
            [k for k in passed if 1000 * rows[k]["mass_mDa"] <= level * rules["reference_mDa"]],
        )
        for level in rules["budgets_per_mille"]
    }
    future = [k for k in names if k in predictions]
    nominations = [k for k in future if predictions[k]["joint"]]
    predicted = eligible(rows, nominations)
    winners = eligible(rows, [k for k in future if k in passed])
    return dict(
        candidates=len(names),
        decisions=dict(Counter(outcomes[k] for k in names)),
        **eligible(rows, passed),
        budgets=available,
        ring_passed=ring in passed,
        lighter_than_ring=sorted(k for k in passed if rows[k]["mass_mDa"] < reference),
        forecast=dict(
            eligible=predicted,
            actual=winners,
            n=len(future),
            counts=dict(Counter(outcomes[k] for k in future)),
            correct=sum((k in nominations) == (k in passed) for k in future),
            always_yes=sum(k in passed for k in future),
            selected_passed=[k for k in predicted["lightest"] if k in passed],
        ),
    )


def score(config, rules, plan, trials):
    drawings = plan["drawings"]
    if set(trials) != set(FIELDS) or any(set(row) != set(drawings) for row in trials.values()):
        raise ValueError("Incomplete two-rim results")
    readings = {
        field: {k: q.describe(config, row[k]) for k in drawings} for field, row in trials.items()
    }
    decisions = {
        k: joint([readings[field][k]["grade"]["status"] for field in FIELDS]) for k in drawings
    }
    cross = {k: q.contrast(readings["original"][k], readings["morse"][k]) for k in drawings}
    change = {}
    for k, row in drawings.items():
        other = "975." + row["body"]
        if row["mask"] == 963 and other in drawings:
            change[row["body"]] = {
                field: q.contrast(readings[field][k], readings[field][other]) for field in FIELDS
            }
    leaders = {
        mode: {
            str(mask): rank(
                drawings, rules, plan["forecast"]["answers"], decisions, mask, balanced=flag
            )
            for mask in MASKS
        }
        for mode, flag in [("all", False), ("balanced", True)]
    }
    return dict(
        states=sum(row["states"] for field in readings.values() for row in field.values()),
        labels=decisions,
        by_field=cross,
        by_size=change,
        leaders=leaders,
        measurements=readings,
    )
