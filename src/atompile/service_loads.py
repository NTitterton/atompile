"""Compare the lightest gears at fixed torques on every opposing pair of sectors."""

from __future__ import annotations

import math
from fractions import Fraction
from statistics import fmean

import numpy as np

from . import path_results as paths
from . import rim_thresholds as rt

op, arc = paths.op, rt.arc
CALIBRATION = ("spring-ring", "reference")
PAIRS = tuple(op.PAIRS)
SIGNS = (1, -1)
LEVELS = ("low", "middle", "high")
AXES = tuple((key, s) for key in PAIRS for s in SIGNS)
STEP = 5
TARGET = Fraction(192, 5)
NOMINAL = 1000


def operating_point(peak):
    """Round down on the exact ratio using the reported binary64 angle."""
    if type(peak) not in (int, float) or not math.isfinite(peak) or peak <= 0:
        raise ValueError("Missing or nonpositive deflection")
    return STEP * (TARGET * NOMINAL // (STEP * Fraction(peak)))


def schedule(ring, reference):
    a, b = map(operating_point, (ring, reference))
    mid = ((a + b) // (2 * STEP)) * STEP
    if not 0 < a < mid < b:
        raise ValueError("Need three distinct positive settings in increasing order")
    return dict(zip(LEVELS, (a, mid, b), strict=True))


def key(pair, sign):
    if pair not in PAIRS or type(sign) is not int or sign not in SIGNS:
        raise ValueError("Unknown opposing pair or sign")
    return pair + ("+" if sign > 0 else "-")


def response(k, first, second):
    """Line through two controls in compliance versus angle at 1000 pN nm."""
    k1, y1 = first
    k2, y2 = second
    if k1 == k2 or any(
        type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in (k, k1, k2, y1, y2)
    ):
        raise ValueError("Invalid stiffness or calibration measurement")
    ratio = (1 / k - 1 / k1) / (1 / k2 - 1 / k1)
    return y1 + (y2 - y1) * ratio, not 0 <= ratio <= 1


def controls(parent, results):
    chosen = {}
    for name in CALIBRATION:
        item = results["gears"][name]
        if (
            item["zero"] != "resolved"
            or item["mass_mDa"] != parent["roster"][name]["mass_mDa"]
            or item["main"]["valid"] != 8
        ):
            raise ValueError("Cannot calibrate this gear")
        data = {}
        spring = parent["spring"][name]["stiffness_A2"]
        for pair in PAIRS:
            actions = item["layouts"][pair]["directions"]
            if len(actions) != 2:
                raise ValueError("Missing direction")
            for action in actions:
                n = action["load"]
                if not action["valid"] or abs(n) != NOMINAL:
                    raise ValueError("Unresolved calibration")
                tag = key(pair, n // NOMINAL)
                y = action["along_mdeg"]
                operating_point(y)
                data[tag] = [spring[pair], y]
        if len(data) != 8 or max(ang for _, ang in data.values()) != item["main"]["worst_mdeg"]:
            raise ValueError("Changed worst calibration angle")
        chosen[name] = data
    return chosen


def predict(parent, results, plan):
    paths.verify(plan)
    refs = controls(parent, results)
    levels = schedule(*(max(y for _, y in refs[n].values()) for n in CALIBRATION))
    order = {}
    for arm in paths.METHODS:
        for saving in paths.TARGETS:
            info = plan["slots"][arm][str(saving)]
            if not info or info["tag"] in order:
                raise ValueError("Expected ten unique nominated bodies")
            order[info["tag"]] = (arm, 100 - saving)
    profiles = {}
    for name in (*order, *CALIBRATION):
        is_control = name in CALIBRATION
        stock = parent if is_control else plan
        attrs = stock["roster"][name]
        if is_control:
            role, cap = "control", None
            ks = parent["spring"][name]["stiffness_A2"]
        else:
            role, cap = order[name]
            ks = dict(zip(PAIRS, plan["nominees"][name]["k_A2"], strict=True))
        angles = {}
        for pair, sign in AXES:
            axis = key(pair, sign)
            y, extra = response(ks[pair], *(refs[n][axis] for n in CALIBRATION))
            angles[axis] = dict(deflection_mdeg=y, extrapolated=extra)
        profiles[name] = dict(
            arm=role,
            cap=cap,
            mass_mDa=attrs["mass_mDa"],
            follower_atoms=attrs["follower_atoms"],
            estimates=angles,
        )
    return dict(calibration=refs, torques=levels, profiles=profiles)


def check(z, x, shares, initial, data, entry):
    """Rebuild service forces as in rim_thresholds.check, using the five-unit grid."""
    n = entry["nominal_pN_nm"]
    if (
        type(n) is not int
        or n == 0
        or n % STEP
        or data.shape != (len(z), 6)
        or initial.shape != data.shape
        or not np.isfinite(data).all()
        or not np.isfinite(initial).all()
    ):
        raise ValueError("Unexpected load or state")
    hub, field = rt.state.applied(z, x, shares)
    xyz, force = data[:, :3], data[:, 3:]
    if not np.array_equal(xyz[hub], x[hub]) or not np.array_equal(initial[hub, :3], x[hub]):
        raise ValueError("Moved support")
    delta = xyz - initial[:, :3]
    load = field * (n / rt.EV)
    reaction = np.where(hub[:, None], -force, load)
    axes = rt.design.projections(rt.design.unit(z, x), delta)
    shift = float(axes @ rt.design.weights(shares)) / rt.design.CONVERT
    work = math.fsum(np.sum(delta * load, axis=1))
    rt.close(work, shift * n / rt.EV, 1e-12)
    stats = dict(
        shift=shift,
        axial_pN_nm=float(np.cross(xyz, load)[:, 2].sum() * rt.EV),
        max_departure_A=float(np.linalg.norm(delta, axis=1).max()),
        max_relaxation_A=float(np.linalg.norm(xyz - x, axis=1).max()),
        free_norm_eV_A=float(np.linalg.norm((force + load)[~hub])),
        internal_net_eV_A=float(np.linalg.norm(force.sum(0))),
        internal_moment_eV=float(np.linalg.norm(np.cross(xyz, force).sum(0))),
        balance_eV_A=float(np.linalg.norm(reaction.sum(0))),
        moment_error_pN_nm=float(np.linalg.norm(np.cross(xyz, reaction).sum(0)) * rt.EV),
    )
    for key, val in stats.items():
        rt.close(val, entry[key], 1e-12 if key == "shift" else 5e-8)
    net = (load.sum(0) * (10 * rt.EV)).tolist()
    for measured, saved in zip(net, entry["external_force_pN"], strict=True):
        rt.close(measured, saved, 1e-8)
    return dict(**stats, net_pN=net, readings_mdeg=axes.tolist(), work_eV=work)


def margin(x):
    lo, hi = arc.BAND
    return min(x - lo, hi - x)


def evaluate(row, load, profile, fields, limits):
    if type(load) is not int or load <= 0 or load % STEP or row["magnitude"] != load:
        raise ValueError("Unexpected test torque")
    if set(row["loads"]) != {key(*v) for v in AXES}:
        raise ValueError("Need both signs of all four pairs")
    status = arc.point(row["zero"], 0, limits)
    zero = row["zero"]["record"]
    steps, errors = {}, []
    for pair, s in AXES:
        tag = key(pair, s)
        entry = row["loads"][tag]
        if status == "stopped" and entry["record"] is not None:
            raise ValueError("Cannot load a missing reference")
        f = fields[pair]
        if f["shares"] != op.layout(pair):
            raise ValueError("Different sector shares")
        arg = {**f, **profile["estimates"][tag]}
        test = rt.one(zero, entry, s * load, arg, limits)
        if status != "resolved":
            test.update(passed=False, returns=False, error_mdeg=None)
        if test["error_mdeg"] is not None:
            errors.append(test["error_mdeg"])
        valid = status == "resolved" and test["status"] == "resolved"
        test.update(
            valid=valid,
            predicted=margin(test["estimate_mdeg"]) >= 0,
            margin_mdeg=margin(test["along_mdeg"]) if valid else None,
        )
        steps[tag] = test
    valid = [e["along_mdeg"] for e in steps.values() if e["valid"]]
    return dict(
        nominal_pN_nm=load,
        zero=status,
        valid=len(valid),
        passed=all(v["passed"] for v in steps.values()),
        predicted=all(v["predicted"] for v in steps.values()),
        successes=sum(v["passed"] for v in steps.values()),
        returned=sum(v["returns"] for v in steps.values()),
        minimum_mdeg=min(valid, default=None),
        maximum_mdeg=max(valid, default=None),
        margin_mdeg=min(map(margin, valid)) if len(valid) == 8 else None,
        mae_mdeg=fmean(map(abs, errors)) if errors else None,
        directions=steps,
    )


def group(items, loads):
    """Retain each level. Never infer success between two passing loads."""
    if tuple(sorted(loads)) != tuple(sorted(LEVELS)) or not all(
        loads[a] < loads[b] for a, b in zip(LEVELS[:-1], LEVELS[1:], strict=True)
    ):
        raise ValueError("Invalid torque grid")
    if set(items) != set(LEVELS):
        raise ValueError("Missing setting")
    good = [loads[k] for k in LEVELS if items[k]["passed"]]
    expected = [loads[k] for k in LEVELS if items[k]["predicted"]]
    prefix = None
    for level in LEVELS:
        if not items[level]["passed"]:
            break
        prefix = loads[level]
    margins = [items[k]["margin_mdeg"] for k in LEVELS]
    return dict(
        passing_pN_nm=good,
        expected_pN_nm=expected,
        prefix_pN_nm=prefix,
        peak_pN_nm=max(good, default=None),
        full=len(good) == 3,
        forecast=len(expected) == 3,
        margin_mdeg=min(margins) if None not in margins else None,
        levels=items,
    )


def winners(group, ok):
    eligible = [tag for tag, x in group.items() if ok(x)]
    mass = min((group[tag]["mass_mDa"] for tag in eligible), default=None)
    return dict(
        qualifying=sorted(eligible),
        minimum_mDa=mass,
        lightest=sorted(tag for tag in eligible if group[tag]["mass_mDa"] == mass),
    )


def highest(group, metric):
    scores = [u[metric] for u in group.values() if u[metric] is not None]
    n = max(scores, default=None)
    return dict(torque_pN_nm=n, **winners(group, lambda row: n is not None and row[metric] == n))


def event(group):
    matrix = {}
    for k in (*LEVELS, "all"):
        truth = winners(group, lambda x, k=k: x["full"] if k == "all" else x["levels"][k]["passed"])
        pred = winners(
            group, lambda x, k=k: x["forecast"] if k == "all" else x["levels"][k]["predicted"]
        )
        matrix[k] = dict(
            **truth,
            estimated=pred,
            successful_selections=sorted(set(pred["lightest"]) & set(truth["qualifying"])),
            correct=set(pred["lightest"]) == set(truth["lightest"]),
        )
    caps = {}
    for saving in paths.TARGETS:
        cap = 100 - saving
        allowed = {k: v for k, v in group.items() if v["mass_mDa"] * 100 <= paths.REFERENCE * cap}
        caps[str(cap)] = dict(
            limit_mDa=(paths.REFERENCE * cap) // 100,
            candidates=sorted(allowed),
            highest=highest(allowed, "peak_pN_nm"),
            contiguous=highest(allowed, "prefix_pN_nm"),
        )
    return dict(masses=matrix, budgets=caps)


def accuracy(group):
    alllevels = [v for row in group.values() for v in row["levels"].values()]
    pushes = [u for z in alllevels for u in z["directions"].values()]
    errors = [v["error_mdeg"] for v in pushes if v["error_mdeg"] is not None]
    return dict(
        designs=len(group),
        tests=len(alllevels),
        pushes=len(pushes),
        valid=len(errors),
        returns=sum(z["returns"] for z in pushes),
        successes=sum(z["passed"] for z in pushes),
        passes=sum(z["passed"] for z in alllevels),
        false_pass=sum(z["predicted"] and not z["passed"] for z in alllevels),
        false_fail=sum(not z["predicted"] and z["passed"] for z in alllevels),
        mae_mdeg=fmean(map(abs, errors)) if errors else None,
        worst_error_mdeg=max(map(abs, errors), default=None),
    )


def score(plan, records, fields, limits):
    profiles = plan["profiles"]
    levels = plan["torques"]
    if set(records) != set(LEVELS) or any(set(v) != set(profiles) for v in records.values()):
        raise ValueError("Incomplete design matrix")
    bodies = {}
    for tag, candidate in profiles.items():
        zero = records["low"][tag]["zero"]
        entries = {}
        for k in LEVELS:
            row = records[k][tag]
            if row["name"] != tag or row["level"] != k or row["zero"] != zero:
                raise ValueError("Different starting geometry")
            entries[k] = evaluate(row, levels[k], candidate, fields, limits)
        bodies[tag] = dict(
            arm=candidate["arm"],
            cap=candidate["cap"],
            mass_mDa=candidate["mass_mDa"],
            **group(entries, levels),
        )
    new = {k: v for k, v in bodies.items() if k not in CALIBRATION}
    arms = {m: {k: v for k, v in new.items() if v["arm"] == m} for m in paths.METHODS}
    return dict(
        bodies=bodies,
        methods={k: event(v) for k, v in arms.items()},
        combined=event(new),
        summary=accuracy(new),
        calibration_checks=accuracy({k: bodies[k] for k in CALIBRATION}),
    )
