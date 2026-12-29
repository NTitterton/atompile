"""Compare the same load and release schedule with different interactions."""

from __future__ import annotations

from collections import Counter

from . import compliance as c
from . import regrow_results as r

MODES = ("original", "morse", "without_lj", "without_torsion", "rebo")


def describe(cfg, trial):
    readings = trial["readings"]
    grade = r.assess(cfg, trial)
    resolved = grade["status"] != "unresolved"
    if resolved and (len(grade["loaded_mdeg"]) != 4 or len(grade["return_site_A"]) != 4):
        raise ValueError("Incomplete cycles")
    return dict(
        grade=grade,
        states=len(readings),
        failure=trial["failure"],
        zero_mdeg=c.number(readings[0]["angle_mdeg"]) if readings else None,
        peak_mdeg=max(grade["loaded_mdeg"]) if resolved else None,
        return_A=max(grade["return_site_A"]) if resolved else None,
        return_mdeg=max(grade["return_mdeg"]) if resolved else None,
    )


def contrast(a, b):
    """Pair the same drawing. Never fill in absent or invalid travel with zero."""
    x, y = a["grade"]["status"], b["grade"]["status"]
    if x not in r.STATES or y not in r.STATES:
        raise ValueError("Unknown state")
    ok = "unresolved" not in (x, y)
    return dict(
        status=[x, y],
        comparable=ok,
        change={
            k: c.number(b[k]) - c.number(a[k]) if ok else None
            for k in ("zero_mdeg", "peak_mdeg", "return_A", "return_mdeg")
        },
    )


def winners(drawings, records, modes):
    rows = [
        (drawings[name]["mass_mDa"], name)
        for name in drawings
        if all(records[k][name]["grade"]["status"] == "passed" for k in modes)
    ]
    minimum = min((m for m, _ in rows), default=None)
    return dict(
        passed=len(rows),
        qualifiers=[u for _, u in sorted(rows)],
        minimum_mDa=minimum,
        lightest=sorted(u for m, u in rows if m == minimum),
    )


def score(config, plan, trials):
    drawings = plan["drawings"]
    if (
        set(trials) != set(MODES)
        or not drawings
        or any(set(group) != set(drawings) for group in trials.values())
    ):
        raise ValueError("Incomplete comparison")
    if any(type(v["mass_mDa"]) is not int or v["mass_mDa"] <= 0 for v in drawings.values()):
        raise ValueError("Invalid mass")
    outcomes = {}
    totals = {}
    for field in MODES:
        rows = {k: describe(config, trials[field][k]) for k in drawings}
        counts = Counter(row["grade"]["status"] for row in rows.values())
        outcomes[field] = rows
        totals[field] = {k: counts[k] for k in r.STATES}
    titles = {mode: winners(drawings, outcomes, [mode]) for mode in MODES}
    titles["both"] = winners(drawings, outcomes, MODES[:2])
    changed = {
        field: {k: contrast(outcomes["original"][k], outcomes[field][k]) for k in drawings}
        for field in MODES[1:]
    }
    return dict(
        states=sum(x["states"] for field in outcomes.values() for x in field.values()),
        totals=totals,
        leaders=titles,
        comparisons=changed,
        drawings=outcomes,
    )
