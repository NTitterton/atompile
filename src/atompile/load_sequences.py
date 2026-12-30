"""Check every local release against both its own start and a common path reference."""

from __future__ import annotations

import math

from . import prepared_gears as p
from . import return_scores as repairs

s, r = p.service, repairs.task
RULES = "fc3a5a66457bd8051e6502606685c5b916187e8da9f99e8e6ba36db759725411"
ROLES = ("untreated", "prepared", "edited", "regular", "light", "solid")
MODES = ("descending", "ascending")
FIRST = ("high", "04-")
N = 24
ENERGY = s.arc.recovery.ENERGY
DISTANCE = s.arc.recovery.THRESHOLDS[1]


def validate(plan, prepared, drawing, picks):
    r.inspect(drawing)
    winner = picks["primary"]["moves"]["league"]
    f = prepared["bodies"]
    expected = dict(
        untreated=f["primary"],
        prepared=f["primary"],
        edited=repairs.name(drawing, winner),
        regular=f["repeated"],
        light=f["light"],
        solid=f["solid"],
    )
    if (
        plan["version"] != "load-sequences-1"
        or plan["order"] != list(ROLES)
        or plan["modes"] != list(MODES)
        or plan["gears"] != expected
        or plan["edit"] != winner
        or tuple(plan["preparation"]) != FIRST
        or prepared["initial_sha256"]["primary"] != plan["initial_sha256"]
        or plan["levels"] != p.TORQUES
        or plan["directions"] != [s.key(a, b) for a in s.PAIRS for b in (-1, 1)]
        or plan["bounds"]
        != dict(deflection_mdeg=list(s.arc.BAND), maximum_A=DISTANCE, energy_eV=ENERGY)
    ):
        raise ValueError("Different controls, schedule or criteria")


def schedule(mode):
    if mode not in MODES:
        raise ValueError("Specify a path order")
    steps = [
        (level, s.key(pair, sign))
        for level in reversed(s.LEVELS)
        for pair in s.PAIRS
        for sign in (-1, 1)
    ]
    return steps if mode == "descending" else steps[::-1]


def torque(level, axis):
    if level not in p.TORQUES or axis not in [s.key(*v) for v in s.AXES]:
        raise ValueError("Unknown load")
    return p.TORQUES[level] * (1 if axis[-1] == "+" else -1)


def movement(z, first, current):
    return s.arc.recovery.displacements(z, first[:, :3], current[:, :3])


def maximum(drift):
    if set(drift) != {"C", "H"}:
        raise ValueError("Missing species")
    for item in drift.values():
        v = item["maximum_A"]
        counts = item["shifted"]
        if (
            not isinstance(v, float)
            or not math.isfinite(v)
            or not 0 <= item["rms_A"] <= v + 1e-12
            or type(item["peak"]) is not int
            or item["peak"] < 0
            or len(counts) != 3
            or any(type(k) is not int or k < 0 for k in counts)
            or counts != sorted(counts, reverse=True)
            or any(
                bool(n) != (v > threshold)
                for n, threshold in zip(counts, s.arc.recovery.THRESHOLDS, strict=True)
            )
        ):
            raise ValueError("Invalid displacement summary")
    return max(v["maximum_A"] for v in drift.values())


def cumulative(first, entry, drift):
    back = entry["release"]
    if back is None or back["record"] is None:
        if drift is not None:
            raise ValueError("No coordinates to compare")
        return None
    delta = back["record"]["energy_eV"] - first["energy_eV"]
    d = maximum(drift)
    if not math.isfinite(delta):
        raise ValueError("Nonfinite energy")
    return dict(max_A=d, change_eV=delta, within=d <= DISTANCE and abs(delta) <= ENERGY)


def progress(zero, action, level, axis, profile, op):
    field = op["fields"][axis[:2]]
    if field["shares"] != s.op.layout(axis[:2]):
        raise ValueError("Wrong force field")
    layout = {**field, **profile["estimates"][axis]}
    point = s.rt.one(zero, action, torque(level, axis), layout, op["limits"])
    proceed = point["status"] == "resolved" and point["back"]["status"] == "resolved"
    return point, proceed


def classify(first, previous, item, level, axis, profile, op):
    if (item["level"], item["axis"]) != (level, axis) or item["from"] != previous["state_sha256"]:
        raise ValueError("Broken order or reset to a different starting point")
    pulse = item["pulse"]
    point, ok = progress(previous, pulse, level, axis, profile, op)
    drift = cumulative(first, pulse, item["drift"])
    back = point["back"]
    if (
        drift is not None
        and previous["state_sha256"] == first["state_sha256"]
        and item["drift"] != pulse["release"]["audit"]["unloaded"]
    ):
        raise ValueError("Local and common reference coincide")
    if not ok and point["passed"]:
        raise ValueError("An unresolved step cannot pass")
    out = dict(
        level=level,
        axis=axis,
        attempted=True,
        resolved=ok,
        local=point["passed"],
        cumulative=drift,
        passed=bool(point["passed"] and drift and drift["within"]),
        return_A=back.get("max_A") if back else None,
        deflection_mdeg=point["along_mdeg"],
        returned=point["returns"],
        actual_pN_nm=point["actual_pN_nm"],
    )
    new = p.prior.center(pulse["release"], op["limits"]) if ok else None
    return out, new


def summarize(points, independent):
    keys = [(v["level"], v["axis"]) for v in points]
    if (
        len(points) != N
        or len(set(keys)) != N
        or set(keys) != set(independent)
        or any(points[j]["attempted"] != points[j - 1]["resolved"] for j in range(1, len(points)))
    ):
        raise ValueError("Missing requests or restarted a failed path")
    gained = []
    lost = []
    first = None
    for j, (key, v) in enumerate(zip(keys, points, strict=True)):
        earlier = independent[key]["passed"]
        if v["passed"] != earlier:
            (gained if v["passed"] else lost).append(list(key))
        if not v["passed"] and first is None:
            first = dict(step=j + 1, level=key[0], axis=key[1])
    end = [v["cumulative"] for v in points if v["cumulative"] is not None]
    return dict(
        attempted=sum(v["attempted"] for v in points),
        resolved=sum(v["resolved"] for v in points),
        returned=sum(v["returned"] for v in points),
        local=sum(v["local"] for v in points),
        passed=sum(v["passed"] for v in points),
        full=first is None,
        first_miss=first,
        gained=gained,
        lost=lost,
        max_step_A=max((v["return_A"] for v in points if v["return_A"] is not None), default=None),
        max_path_A=max((v["max_A"] for v in end), default=None),
        max_path_eV=max((abs(v["change_eV"]) for v in end), default=None),
        last=points[-1]["cumulative"],
        points=points,
    )


def path(plan, trial, role, mode, profile, op, reset, independent):
    gear = plan["gears"][role]
    if (
        trial["role"] != role
        or trial["mode"] != mode
        or trial["gear"] != gear
        or trial["rules"] != RULES
        or trial["zero"] != reset[schedule(mode)[0][0]][gear]["zero"]
        or role == "prepared"
        and trial["zero"]["record"]["state_sha256"] != plan["initial_sha256"]
    ):
        raise ValueError("Different drawing or initial state")
    status = s.arc.point(trial["zero"], 0, op["limits"])
    first = trial["zero"]["record"] if status == "resolved" else None
    previous = first
    points = []
    it = iter(trial["steps"])
    for j, (level, axis) in enumerate(schedule(mode)):
        if previous is None:
            points.append(
                dict(
                    level=level,
                    axis=axis,
                    attempted=False,
                    resolved=False,
                    local=False,
                    cumulative=None,
                    passed=False,
                    return_A=None,
                    deflection_mdeg=None,
                    returned=False,
                    actual_pN_nm=None,
                )
            )
            continue
        item = next(it, None)
        if item is None or (j == 0 and item["pulse"] != reset[level][gear]["loads"][axis]):
            raise ValueError("Missing measurement or different first cycle")
        result, previous = classify(first, previous, item, level, axis, profile, op)
        if j == 0 and result["passed"] != independent[level, axis]["passed"]:
            raise ValueError("The first cycle and the independent trial must agree")
        points.append(result)
    if next(it, None) is not None:
        raise ValueError("Unexpected continuation")
    return summarize(points, independent)


def report(plan, data, profiles, op, baselines):
    if set(data) != set(ROLES) or set(baselines) != set(ROLES):
        raise ValueError("Missing drawing")
    output = {}
    for role in ROLES:
        if (
            set(data[role]) != set(MODES)
            or data[role]["ascending"]["zero"] != data[role]["descending"]["zero"]
        ):
            raise ValueError("Different starts across paths")
        reset, independent = baselines[role]
        profile = profiles[plan["gears"][role]]
        scores = {
            k: path(plan, data[role][k], role, k, profile, op, reset, independent) for k in MODES
        }
        output[role] = dict(
            gear=plan["gears"][role],
            mass_mDa=profile["mass_mDa"],
            prepared_steps=2 * int(role == "prepared"),
            passes=sum(v["passed"] for v in scores.values()),
            local=sum(v["local"] for v in scores.values()),
            full=all(v["full"] for v in scores.values()),
            paths=scores,
        )
    return dict(requests=len(ROLES) * 2 * N, passed=output["prepared"]["full"], results=output)
