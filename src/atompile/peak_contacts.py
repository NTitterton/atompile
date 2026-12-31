"""Compare static reactions at fixed angular positions recovered from rigid launches."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from itertools import product
from statistics import fmean, median

import numpy as np

from . import mesh_state as force

PIN = "f09693e7326a904c5d29a0394b18302a1f1c8ac9d71409c885cbf555eaa6bce5"
NAMES = ("both-34-042", "ring-94")
METHODS = ("unloaded", "middle")
DIRECTIONS = ("cold_forward", "cold_reverse")
FINE = "1.25fs"
POSITIONS = 16
AXIS = [81.5, 0.0, -5.75]
PROBES = (4e-4, 2e-4)
TOL = {
    "max_mobile_eV_A": 0.000001,
    "mismatched_initial_field": 1e-8,
    "max_contact_force_error_nN": 0.00001,
    "max_contact_torque_error_pN_nm": 0.01,
    "max_net_force_eV_A": 0.000001,
    "max_net_moment_eV": 0.00001,
    "max_hub_moment_error_pN_nm": 0.05,
    "max_hub_force_error_nN": 0.0005,
    "fresh_energy_eV": 0.000002,
    "fresh_force_eV_A": 0.000002,
    "max_force_derivative_error_nN": 0.0001,
    "max_torque_derivative_error_pN_nm": 0.02,
    "min_gap_sigma": 0.68,
    "max_follower_angle_rad": 2e-13,
}


def stamp(value):
    return hashlib.sha256(
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate(cfg):
    if (
        cfg["version"] != "peak-contacts-1"
        or tuple(cfg["source_designs"]) != NAMES
        or cfg["positions"] != POSITIONS
        or tuple(cfg["directions"]) != DIRECTIONS
        or tuple(cfg["alignments"]) != METHODS
        or cfg["window_ps"] != 672
        or cfg["step_fs"] != 1.25
        or cfg["shafts_A"] != AXIS
        or cfg["repeat"] != 2
        or cfg["limits"] != TOL
        or cfg["peaks"] != 128
        or cfg["poses"] != 256
    ):
        raise ValueError("Different peak contact design")


def launches():
    return product(NAMES, range(POSITIONS), DIRECTIONS, METHODS)


def poses():
    return [(*job, n) for job in launches() for n in NAMES]


def event(source, position, direction, method, row):
    """Use the first interval of the fine run, including launches with failed grades."""
    if (
        source not in NAMES
        or type(position) is not int
        or not 0 <= position < POSITIONS
        or direction not in DIRECTIONS
        or method not in METHODS
    ):
        raise ValueError("Unrecognized launch")
    first = row["intervals"][0]
    point = first["peak"]
    if len(point) != 14 or not all(math.isfinite(v) for v in point):
        raise ValueError("Bad peak sample")
    instant = point[0]
    reaction = force.NN * math.sqrt(math.fsum(v * v for v in point[7:10]))
    if (
        not 0 <= instant <= first["end"][0] <= 672
        or instant != round(instant / 0.00125) * 0.00125
        or abs(reaction - first["result"]["peak_reaction_nn"]) > 1e-10
    ):
        raise ValueError("Changed peak time or support")
    start = position % 8
    return dict(
        key=[source, position, direction, method],
        trace=row["trace"],
        peak=point,
        pose=[point[1] + start * (math.tau / 8), point[2], AXIS[0], AXIS[2]],
        rigid_nN=reaction,
    )


def rigid_consistency(event, contact):
    """A stored torque is exerted by a contact. A holding torque has the opposite sign."""
    x = event["peak"]
    direct = [
        contact["energy_eV"],
        *contact["force_eV_A"],
        -contact["input_pN_nm"] / force.EV_TO_PN_NM,
        -contact["output_pN_nm"] / force.EV_TO_PN_NM,
        contact["gap"],
    ]
    error = max(abs(a - b) for a, b in zip(direct, x[6:13], strict=True))
    if (
        not math.isfinite(error)
        or error > TOL["mismatched_initial_field"]
        or abs(event["rigid_nN"] - contact["support_nN"]) > 1e-8
    ):
        raise ValueError("Peak pose failed the independent contact calculation")
    return error


def vector(x):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Invalid force vector")
    return v


def support(state):
    """Net force on the follower in nN, independently of the hub reactions."""
    return force.norm(vector(state["follower"]["force_eV_A"])) * force.NN


def derivatives(final, shifts, twists):
    """Translate the entire follower. Holding moments are positive energy derivatives."""
    if len(shifts) != 3 or len(twists) != 2:
        raise ValueError("Missing derivative")

    def check(values):
        a, b = values
        d = (4 * b - a) / 3
        if not math.isfinite(d):
            raise ValueError("Invalid finite difference")
        return d

    raw = vector([check(v) for v in shifts])
    errors = []
    for side, saved in zip(("driver", "follower"), twists, strict=True):
        d = check(saved["differences_pN_nm"])
        if d != saved["extrapolated_pN_nm"]:
            raise ValueError("Changed moment difference")
        errors.append(abs(final[side]["total_pN_nm"] - d))
    return dict(
        force_nN=raw.tolist(),
        error_nN=force.norm(raw - vector(final["follower"]["force_eV_A"]) * force.NN),
        error_pN_nm=max(errors),
    )


def check_state(state):
    issues = []
    if (
        abs(state["follower"]["angle_rad"]) > TOL["max_follower_angle_rad"]
        or abs(state["driver"]["angle_rad"]) > TOL["max_follower_angle_rad"]
    ):
        raise ValueError("An angular support moved")
    contact = state["contact"]
    if contact["reactive"]:
        issues.append("reactive")
    if contact["gap"] < TOL["min_gap_sigma"]:
        issues.append("gap")
    for key in ("driver", "follower"):
        edges = state[key]["connectivity"]
        if edges["lost"]:
            issues.append(key + "_lost")
        if edges["inner"]:
            issues.append(key + "_inner")
    for key, bound in (
        ("contact_error_nN", "max_contact_force_error_nN"),
        ("contact_error_pN_nm", "max_contact_torque_error_pN_nm"),
        ("net_eV_A", "max_net_force_eV_A"),
        ("moment_eV", "max_net_moment_eV"),
    ):
        if not 0 <= state[key] <= TOL[bound]:
            issues.append(key)
    return issues


def grade(row):
    if row["stop"] is not None:
        if row["state"] is not None:
            raise ValueError("Unexpected stopped state")
        return ["stop"]
    reasons = []
    for k in ("start", "final"):
        reasons.extend(k + "_" + r for r in check_state(row[k]))
    if not row["solver"]["solved"] or row["final"]["mobile_eV_A"] > TOL["max_mobile_eV_A"]:
        reasons.append("residual")
    if row["solver"]["turn_rad"] or row["solver"]["drop_eV"] < 0:
        raise ValueError("Unexpected external work")
    for key in ("driver", "follower"):
        body = row["final"][key]
        if body["remaining_pN_nm"] > TOL["max_hub_moment_error_pN_nm"]:
            reasons.append(key + "_moment")
        if abs(body["support_nN"] - support(row["final"])) > TOL["max_hub_force_error_nN"]:
            reasons.append(key + "_force")
    for key in ("fresh_energy_eV", "fresh_force_eV_A"):
        if not 0 <= row[key] <= TOL[key]:
            reasons.append(key)
    diff = derivatives(row["final"], row["shifts_nN"], row["rotations"])
    if diff != row["differences"]:
        raise ValueError("Inconsistent derivative report")
    if diff["error_nN"] > TOL["max_force_derivative_error_nN"]:
        reasons.append("translation")
    if diff["error_pN_nm"] > TOL["max_torque_derivative_error_pN_nm"]:
        reasons.append("rotation")
    return reasons


def summary(values):
    if not values:
        return None
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite pressures")
    return dict(
        n=len(values),
        minimum=min(values),
        mean=fmean(values),
        median=median(values),
        maximum=max(values),
    )


def pairs(items):
    """The first value minus the second. Keep every matched ID and signed difference."""
    missing = [i for i, a, b in items if a is None or b is None]
    rows = [(i, a, b, a - b) for i, a, b in items if a is not None and b is not None]
    block = dict(
        first=summary([a for _, a, _, _ in rows]),
        second=summary([b for _, _, b, _ in rows]),
        difference=summary([x for *_, x in rows]),
        positive=sum(x > 0 for *_, x in rows),
        negative=sum(x < 0 for *_, x in rows),
        equal=sum(x == 0 for *_, x in rows),
        by_position=rows,
    )
    return dict(
        expected=len(items),
        matched=len(rows),
        missing=missing,
        available=block,
        full_difference=None if missing else block["difference"],
    )


def compare(reactions):
    if set(reactions) != set(poses()):
        raise ValueError("Expected the full crossed peak schedule")
    order = list(product(range(POSITIONS), DIRECTIONS))
    alignment = {}
    flexibility = {}
    crossed = {}
    for source in NAMES:

        def measure(key, which):
            return reactions[key][which]

        alignment[source] = {
            f: pairs(
                [
                    (
                        [j, d],
                        measure((source, j, d, METHODS[0], source), f),
                        measure((source, j, d, METHODS[1], source), f),
                    )
                    for j, d in order
                ]
            )
            for f in ("rigid", "relaxed")
        }
        crossed[source] = {}
        flexibility[source] = {}
        for method in METHODS:
            items = []
            release = []
            for j, d in order:
                light, regular = [reactions[source, j, d, method, k] for k in NAMES]
                if abs(light["rigid"] - regular["rigid"]) > 1e-8:
                    raise ValueError("Changed exterior reaction")
                items.append(([j, d], light["relaxed"], regular["relaxed"]))
                current = reactions[source, j, d, method, source]
                release.append(([j, d], current["rigid"], current["relaxed"]))
            crossed[source][method] = pairs(items)
            flexibility[source][method] = pairs(release)
    return dict(
        unloaded_minus_middle_nN=alignment,
        light_minus_regular_nN=crossed,
        rigid_minus_relaxed_nN=flexibility,
    )


def score(plan, rows):
    events = {tuple(v["key"]): v for v in plan}
    if len(events) != len(plan) or list(events) != list(launches()) or len(rows) != 256:
        raise ValueError("Missing peak contacts")
    reactions = {}
    reasons = Counter()
    unavailable = []
    complete = []
    for job, row in zip(poses(), rows, strict=True):
        source = events[job[:4]]
        if row["key"] != list(job) or row["event"] != stamp(source) or row["flags"] != grade(row):
            raise ValueError("Different task order, angle or validity")
        rigid = source["rigid_nN"]
        relaxed = None
        if row["stop"] is None:
            if rigid_consistency(source, row["start"]["contact"]) != row["reconstruction_error"]:
                raise ValueError("Different peak reaction")
            complete.append(row)
        if row["flags"]:
            unavailable.append([list(job), row["flags"]])
            reasons.update(row["flags"])
        else:
            relaxed = support(row["final"])
        reactions[job] = dict(rigid=rigid, relaxed=relaxed)
    valid = [r for r in complete if not r["flags"]]
    diagnostics = dict(
        worst_mobile_eV_A=summary([r["final"]["mobile_eV_A"] for r in complete]),
        force_error_nN=summary([r["differences"]["error_nN"] for r in complete]),
        moment_error_pN_nm=summary([r["differences"]["error_pN_nm"] for r in complete]),
        contact_error_nN=summary([r["final"]["contact_error_nN"] for r in complete]),
        hub_error_nN=summary(
            [
                abs(r["final"][side]["support_nN"] - support(r["final"]))
                for r in complete
                for side in ("driver", "follower")
            ]
        ),
        translation_A=summary(
            [
                max(r["final"][side]["deformation_A"] for side in ("driver", "follower"))
                for r in valid
            ]
        ),
        fresh_forces_eV_A=summary([r["fresh_force_eV_A"] for r in complete]),
        fresh_energy_eV=summary([r["fresh_energy_eV"] for r in complete]),
        energy_drop_eV=summary([r["solver"]["drop_eV"] for r in valid]),
        gap=summary([r["final"]["contact"]["gap"] for r in valid]),
        extra={
            k: summary(
                [
                    sum(r["final"][side]["connectivity"][k] for side in ("driver", "follower"))
                    for r in complete
                ]
            )
            for k in ("extra_cc", "extra_ch", "extra_hh", "lost", "inner")
        },
    )
    return dict(
        poses=len(rows),
        completed=len(complete),
        states=len(complete),
        valid=len(valid),
        omissions=unavailable,
        reasons=dict(sorted(reasons.items())),
        diagnostics=diagnostics,
        force_calls=sum(r["solver"]["evaluations"] + 23 for r in complete),
        **compare(reactions),
    )
