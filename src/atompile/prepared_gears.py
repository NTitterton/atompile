"""Grade one prepared state per drawing while keeping the original failures."""

from __future__ import annotations

from . import conditioned_rim as prior
from . import service_loads as service

ROLES = ("primary", "light", "repeated", "solid")
PUSH = "04-"
PREPARATION = "high"
TORQUES = dict(low=875, middle=1070, high=1265)


def cycles(body):
    return {
        (level, key): entry
        for level in service.LEVELS
        for key, entry in body["levels"][level]["directions"].items()
    }


def eligible(before):
    """Apply the four retrospective selection rules to the untreated scores."""
    if before["torques"] != TORQUES:
        raise ValueError("Wrong operating points")
    draws = before["bodies"]
    candidates = {w: b for w, b in draws.items() if b["arm"] != "control"}
    if len(candidates) != 10 or not draws["reference"]["full"]:
        raise ValueError("Need all untreated scores")

    def near_pass(b):
        table = cycles(b)
        return (
            len(table) == 24
            and all(x["valid"] and x["margin_mdeg"] >= 0 for x in table.values())
            and [k for k, x in table.items() if not x["returns"]] == [(PREPARATION, PUSH)]
        )

    (main,) = [w for w, b in candidates.items() if near_pass(b)]
    light = min(
        (
            w
            for w, b in candidates.items()
            if b["prefix_pN_nm"] is not None and b["prefix_pN_nm"] >= 1070
        ),
        key=lambda w: (candidates[w]["mass_mDa"], w),
    )
    (regular,) = [
        w
        for w, b in candidates.items()
        if b["cap"] == candidates[main]["cap"] and b["arm"] == "ring"
    ]
    result = dict(primary=main, light=light, repeated=regular, solid="reference")
    if len(set(result.values())) != 4 or candidates[main]["cap"] != 96:
        raise ValueError("Overlapping controls")
    return result


def origins(plan, before, raw, limits):
    if eligible(before) != plan["bodies"] or set(plan["initial_sha256"]) != set(ROLES):
        raise ValueError("Changed contestants")
    starts = {}
    for role, w in plan["bodies"].items():
        row = raw[PREPARATION][w]
        shot = row["loads"][PUSH]
        if (
            row["name"] != w
            or row["level"] != PREPARATION
            or row["magnitude"] != 1265
            or shot["record"] is None
            or shot["record"]["nominal_pN_nm"] != -1265
            or not shot["release"]
        ):
            raise ValueError("Missing preparation")
        r = prior.center(shot["release"], limits)
        if r["nominal_pN_nm"] != 0 or r["state_sha256"] != plan["initial_sha256"][role]:
            raise ValueError("Wrong released state")
        starts[w] = r
    return starts


def changed(old, new):
    left, right = cycles(old), cycles(new)
    expected = {(level, service.key(*x)) for level in service.LEVELS for x in service.AXES}
    if set(left) != expected or set(right) != expected:
        raise ValueError("Expected all 24 signed loads")
    a, b = ({k for k, v in items.items() if v["passed"]} for items in (left, right))
    if old["full"] != (len(a) == 24) or new["full"] != (len(b) == 24):
        raise ValueError("Contradictory service decision")
    return dict(
        original=len(a),
        prepared=len(b),
        gained=[list(x) for x in sorted(b - a)],
        lost=[list(x) for x in sorted(a - b)],
        original_full=old["full"],
        prepared_full=new["full"],
        returns=sum(v["returns"] for v in right.values()),
        max_deflection_change_mdeg={
            level: q["maximum_mdeg"] - p["maximum_mdeg"] if q["valid"] == p["valid"] == 8 else None
            for level in service.LEVELS
            for p, q in [(old["levels"][level], new["levels"][level])]
        },
    )


def score(plan, pin, before, starts, info, fields, limits, rows):
    bodies = plan["bodies"]
    expected = set(bodies.values())
    if (
        bodies != eligible(before)
        or set(starts) != expected
        or set(rows) != set(TORQUES)
        or any(set(group) != expected for group in rows.values())
    ):
        raise ValueError("Missing prepared measurements")
    results = {}
    for role in ROLES:
        name = bodies[role]
        src = before["bodies"][name]
        profile = info["profiles"][name]
        old_release = src["levels"][PREPARATION]["directions"][PUSH]["back"]
        levels = {}
        for key, n in TORQUES.items():
            row = rows[key][name]
            if (
                row["name"] != name
                or row["level"] != key
                or row["plan"] != pin
                or row["zero"]["record"] != starts[name]
                or starts[name]["state_sha256"] != plan["initial_sha256"][role]
            ):
                raise ValueError("Substituted initial state or panel")
            levels[key] = service.evaluate(row, n, profile, fields, limits)
        body = service.group(levels, TORQUES)
        results[role] = dict(
            name=name,
            mass_mDa=src["mass_mDa"],
            preparation=old_release,
            changes=changed(src, body),
            full=body["full"],
            levels=levels,
        )
    return dict(
        passed=results["primary"]["full"],
        control=results["solid"]["full"],
        tests=24 * len(results),
        preparations=len(results),
        results=results,
    )
