"""Grade two cold starts after setting the follower angle, including setup costs."""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import exchange_drive as prior

PIN = "c5276dcc4ba8caf063ea8cd769801909044978b6c5b5126297d064dac9be80e4"
grid, motion = prior.grid, prior.motion
PRIMARY, TRANSFER = "both-33", prior.PRIMARY
CONTROLS = ("free-92", "ring-94")
NAMES = (PRIMARY, TRANSFER, *CONTROLS)
METHODS = ("unloaded", "middle", "quarter", "full", "opposite")
COMMON = METHODS[:2]
COLD = motion.STARTS[2:]
LEVELS = (0, -1070, 1070, -267.5, 267.5)
SAMPLES = 257
CAP = 80.0
ATTEMPTS = 1280


def validate(rule, settings, drawings):
    keys = (
        "span_A",
        "axial_A",
        "register",
        "pitch_ps",
        "pitches",
        "support_nN",
        "supply_cap_eV",
        "conditions",
        "drivers",
        "panels",
    )
    if (
        rule["version"] != "start-angle-1"
        or rule["primary"] != PRIMARY
        or rule["transfer"] != TRANSFER
        or tuple(rule["controls"]) != CONTROLS
        or set(drawings) != set(NAMES)
        or rule["mass_mDa"] != {k: r["mass_mDa"] for k, r in drawings.items()}
        or rule["static_successes"] != 8
        or rule["settings"] != {k: settings[k] for k in keys}
        or rule["positions"] != motion.POSITIONS
        or tuple(rule["starts"]) != COLD
        or tuple(rule["methods"]) != METHODS
        or set(rule["angles"]) != set(METHODS)
        or rule["torque_pN_nm"] != grid.MIDDLE
        or settings["loads_pN_nm"][grid.SLOT] != grid.MIDDLE
        or settings["supply_cap_eV"] != CAP
        or settings["support_nN"] != 8
        or rule["path_samples"] != SAMPLES
        or rule["max_offset_pitch"] != 0.30
        or rule["min_clearance_ratio"] != 0.68
        or rule["passes"] != 2
        or rule["attempts_per_pass"] != ATTEMPTS
        or len({r["follower"] for r in drawings.values()}) != len(NAMES)
    ):
        raise ValueError("Changed cold start panel")
    for key in ("driver", "envelope_A", "diameters_A"):
        if any(r[key] != drawings[PRIMARY][key] for r in drawings.values()):
            raise ValueError("Different machine envelope")


def target(angles, method, start):
    """Use half of the sum of the two *angles*, never half a pitch."""
    if (
        start not in COLD
        or method not in METHODS
        or set(angles) != set(LEVELS)
        or any(
            v is not None and (type(v) is not float or not -0.35 < v < 0.35)
            for v in angles.values()
        )
    ):
        raise ValueError("Unexpected equilibrium position or command")
    if angles[0] is None:
        return None
    if method == "middle":
        a, b = angles[-1070], angles[1070]
        return (a + b) / 2 if a is not None and b is not None else None
    signed = {"unloaded": 0, "quarter": 267.5, "full": 1070, "opposite": -1070}[method]
    return angles[signed if start == COLD[0] else -signed]


def preparation(first, last, field):
    """Account for the sampled arc, including both endpoint configurations."""
    if first is None or last is None:
        if field is not None:
            raise ValueError("Unresolved angle with contact samples")
        return {"rejected": ["unseated"], "extra_eV": None}
    q = np.asarray(field)
    if (
        q.shape != (SAMPLES, 8)
        or q.dtype != np.dtype(float)
        or not np.isfinite(q).all()
        or np.min(q[:, 7]) < 0
        or any(type(v) is not float or not -0.35 < v < 0.35 for v in (first, last))
    ):
        raise ValueError("Invalid setup scan")
    if first == last and not (q == q[0]).all():
        raise ValueError("Moving contacts on an unchanged angle")
    peak = float(np.sqrt(np.square(q[:, 1:4]).sum(axis=1)).max() * EV_PER_ANGSTROM_TO_NN)
    gap = float(q[:, 7].min())
    extra = float(np.maximum(np.diff(q[:, 0]), 0).sum())
    moments = [float(np.abs(q[:, k]).max() * EV_TO_PN_NM) for k in (4, 5)]
    if not all(math.isfinite(v) for v in (extra, peak, *moments)):
        raise ValueError("Unbounded preparation")
    reject = []
    if peak > 8:
        reject.append("setup_support")
    if gap < 0.68:
        reject.append("setup_clearance")
    if max(abs(first), abs(last)) > 0.30:
        reject.append("setup_phase")
    return dict(
        extra_eV=extra,
        delta_eV=float(q[-1, 0] - q[0, 0]),
        peak_nN=peak,
        min_gap=gap,
        driver_pN_nm=moments[0],
        follower_pN_nm=moments[1],
        offset_pitch=last - first,
        rejected=reject,
    )


def adjusted(prep, score):
    if prep["extra_eV"] is None:
        if score is not None or prep["rejected"] != ["unseated"]:
            raise ValueError("Unexpected launch without an angle")
        return dict(
            ok=False,
            passed=False,
            blocked=False,
            status="unseated",
            supply_eV=None,
            rejected=["unseated"],
            mean_torque_pN_nm=None,
        )
    if score is None or not math.isfinite(prep["extra_eV"]) or prep["extra_eV"] < 0:
        raise ValueError("Incomplete launch or setup")
    before = score["supply_eV"]
    cost = before + prep["extra_eV"] if before is not None else None
    over = bool(score["passed"] and cost > CAP)
    reasons = score["rejected"] + prep["rejected"] + (["supply"] if over else [])
    ok = score["ok"] and not reasons
    return {
        **score,
        "ok": ok,
        "blocked": over,
        "supply_eV": cost,
        "rejected": reasons,
        "passed": score["passed"] and not prep["rejected"],
    }


def indices():
    return product(range(motion.POSITIONS), ("torque",), COLD)


def grade(original, methods):
    """Replace exactly the two cold torque starts at each of the sixteen positions."""
    grid.launches.matched(original)
    keys = set(indices())
    if set(methods) != set(METHODS) or any(
        set(panel) != set(motion.PANELS) or any(set(values) != keys for values in panel.values())
        for panel in methods.values()
    ):
        raise ValueError("Missing a setup method or a cold start")
    results = {}
    for name, panel in methods.items():
        if name == "unloaded" and any(
            original[step][i] != items[i] for step, items in panel.items() for i in keys
        ):
            raise ValueError("Unloaded control changed")
        all_starts = {p: {**original[p], **panel[p]} for p in motion.PANELS}
        cold = motion.describe(panel)
        both = motion.describe(all_starts)
        warm = motion.describe(motion.service(all_starts, "torque"))
        common = name in COMMON
        successful = motion.successful(*(panel[p] for p in motion.PANELS))
        two_way = [j for j, row in enumerate(cold["by_pair"]) if row == 2]
        results[name] = dict(
            same_angle=common,
            cold=cold,
            two_way=two_way,
            by_direction={s: sum(i[-1] == s for i in successful) for s in COLD},
            torque_starts=warm["passing_both"],
            torque_floor_pN_nm=warm["guaranteed_pN_nm"],
            passing=both["passing_both"],
            floor_pN_nm=both["guaranteed_pN_nm"],
            qualifies=both["all_pass"],
            common_angle_qualifies=common and both["all_pass"],
        )
    return dict(
        methods=results,
        versus_unloaded={
            name: grid.parents.compare(methods["unloaded"], methods[name]) for name in METHODS[1:]
        },
        full_versus_opposite=grid.parents.compare(methods["opposite"], methods["full"]),
    )
