"""Score sustained starts on a seven-angle panel using signed motion and energy."""

from __future__ import annotations

import math
import re
from collections import Counter
from itertools import pairwise, product

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import start_angle as seat
from .torque_rise import close

PIN = "c8ac923b532f83a01eacc9903249dae57d48e81ad4d02d590a21aa4c52003405"
NAMES = (seat.TRANSFER, "ring-94")
PANELS = seat.motion.PANELS
COLD = seat.COLD
ANGLES = {
    "unloaded": ("unloaded", 0.0),
    "middle": ("middle", 0.0),
    "middle-minus": ("middle", -0.5),
    "middle-plus": ("middle", 0.5),
    "nominal": ("nominal", 0.0),
    "nominal-minus": ("nominal", -0.5),
    "nominal-plus": ("nominal", 0.5),
}
WINDOWS = 3
TIME = 672
ATTEMPTS = 896
DEGREES = 22.5
POS = 16
real = seat.motion.g.brake.real
METRICS = frozenset(
    [
        "steps",
        "elapsed_ps",
        "status",
        "ratio_fraction",
        "throughput",
        "late_throughput",
        "driver_turns",
        "follower_turns",
        "peak_speed_ratio",
        "peak_phase_teeth",
        "peak_reaction_nn",
        "min_r_over_sigma",
        "net_work_ev",
        "positive_work_ev",
        "load_work_ev",
        "delta_driver_ev",
        "delta_follower_ev",
        "delta_contact_ev",
        "delta_energy_ev",
        "energy_error_ev",
        "energy_error_fraction",
        "delivery_fraction",
        "work_vs_ideal",
        "admissible",
        "failures",
        "credit",
    ]
)


def validate(cfg):
    if (
        (cfg["primary"], cfg["control"]) != NAMES
        or cfg["positions"] != POS
        or {k: tuple(v) for k, v in cfg["methods"].items()} != ANGLES
        or list(cfg["methods"]) != list(ANGLES)
        or tuple(cfg["starts"]) != COLD
        or cfg["panels"] != {"5fs": 0.005, "1.25fs": 0.00125}
        or cfg["pitch_degrees"] != DEGREES
        or cfg["motor_pN_nm"] != 535
        or cfg["brake_rating_pN_nm"] != 1070
        or cfg["pitch_ps"] != 42
        or cfg["window_ps"] != TIME
        or cfg["windows"] != WINDOWS
        or cfg["cap_eV_per_window"] != seat.CAP
        or cfg["setup_samples"] != seat.SAMPLES
        or cfg["passes"] != 2
        or cfg["attempts_per_pass"] != ATTEMPTS
        or cfg["max_steps"] != ATTEMPTS // 2 * WINDOWS * (134400 + 537600)
    ):
        raise ValueError("Different angle comparison")


def settings(equilibria):
    """Angles are in follower pitches. The error sign never follows the motor sign."""
    where = dict(zip(seat.LEVELS, equilibria, strict=True))
    center = {m: seat.target(where, m, COLD[0]) for m in ("unloaded", "middle")}
    if None in center.values():
        raise ValueError("Missing previously resolved equilibrium")
    center["nominal"] = 0.0
    return {k: center[c] + degrees / DEGREES for k, (c, degrees) in ANGLES.items()}


def boundary(x, source):
    if len(x) != 14 or not all(map(real, x)) or min(x[0], x[5], x[12]) < 0:
        raise ValueError("Invalid shaft boundary")
    p = math.pi / 8
    bias = math.pi + p * (source["clock"] + 0.5)
    close(x[13], x[1] / (2 * p) + (x[2] - bias) / p)


def force(x):
    return math.sqrt(sum(v * v for v in x[7:10])) * EV_PER_ANGSTROM_TO_NN


def window(source, first, interval, moment):
    """Check the two ends of the same uninterrupted run and rederive the gates."""
    if set(interval["result"]) != METRICS or set(interval) != {
        "end",
        "midpoint",
        "fastest",
        "closest",
        "largest_phase",
        "peak",
        "backward_rad",
        "result",
    }:
        raise ValueError("Incomplete interval")
    end, peak, m = interval["end"], interval["peak"], interval["result"]
    samples = [
        first,
        end,
        peak,
        interval["midpoint"],
        interval["fastest"],
        interval["closest"],
        interval["largest_phase"],
    ]
    for point in samples:
        boundary(point, source)
    n, dt = m["steps"], source["dt_ps"]
    if (
        type(n) is not int
        or not 1 <= n <= source["requested_steps"]
        or dt not in (0.005, 0.00125)
        or source["requested_steps"] * dt != TIME
        or source["ratio"] != 0.5
        or not source["cold"]
        or source["request"]["support_nn"] != 8
        or abs(source["torque_pn_nm"]) != 535
        or source["request"]["loads"] != [source["torque_pn_nm"] * 2]
        or any(type(v) is float and not math.isfinite(v) for v in m.values())
        or type(m["admissible"]) is not bool
        or not real(interval["backward_rad"])
    ):
        raise ValueError("Invalid drive, peak or duration")
    duration = dt * n
    close(m["elapsed_ps"], duration)
    close(end[0] - first[0], duration)
    sign = math.copysign(1, source["torque_pn_nm"])
    target = source["target_driver_rad_ps"]
    close(target, sign * 2 * math.tau / TIME)
    close(interval["midpoint"][0], first[0] + dt * (n // 2))
    ordered = sorted(samples, key=lambda x: x[0])
    for x, y in pairwise(ordered):
        if x[0] == y[0] and x != y or x[5] > y[5] or x[0] < first[0] or y[0] > end[0]:
            raise ValueError("Conflicting time or brake readings")
        if x[0] < end[0] and (abs(x[13]) > 0.45 or x[12] < 0.62):
            raise ValueError("Continued after stop")
        close(x[0], round(x[0] / dt) * dt)
    reversal = sum(max(0.0, sign * (x[1] - y[1])) for x, y in pairwise(ordered))
    if reversal > interval["backward_rad"] + 1e-10:
        raise ValueError("Travel contradicts backward motion")
    close(m["peak_speed_ratio"], abs(interval["fastest"][3] / target))
    close(m["min_r_over_sigma"], interval["closest"][12])
    close(m["peak_phase_teeth"], abs(interval["largest_phase"][13]))
    a, b = end[1] - first[1], end[2] - first[2]
    close(m["driver_turns"], a / math.tau)
    close(m["follower_turns"], b / math.tau)
    close(m["peak_reaction_nn"], force(peak))
    if (
        m["min_r_over_sigma"] < 0
        or min(x[12] for x in samples) != interval["closest"][12]
        or max(abs(x[13]) for x in samples) != abs(interval["largest_phase"][13])
        or max(abs(x[3]) for x in samples) != abs(interval["fastest"][3])
        or max(force(x) for x in samples) > force(peak) + 1e-10
        or interval["backward_rad"] < 0
    ):
        raise ValueError("Inconsistent extrema or motion")
    status = "slipped" if abs(end[13]) > 0.45 else "collision" if end[12] < 0.62 else "completed"
    done = status == "completed"
    if (
        status != m["status"]
        or done
        and (duration != TIME or m["peak_phase_teeth"] > 0.45 or m["min_r_over_sigma"] < 0.62)
    ):
        raise ValueError("Inconsistent end of travel")
    torque = source["torque_pn_nm"] / EV_TO_PN_NM
    work = torque * a
    positive = work + abs(torque) * interval["backward_rad"]
    delivered = end[5] - first[5]
    close(m["load_work_ev"], delivered)
    close(m["net_work_ev"], work)
    close(m["positive_work_ev"], positive)
    if m["positive_work_ev"] < 0:
        raise ValueError("Negative positive work")
    kinetic = []
    for key, i in (("driver", 3), ("follower", 4)):
        energy = 0.5 * source[key + "_inertia_ev_ps2"] * (end[i] ** 2 - first[i] ** 2)
        close(m["delta_" + key + "_ev"], energy)
        kinetic.append(energy)
    contact = end[6] - first[6]
    close(m["delta_contact_ev"], contact)
    delta = sum(kinetic) + contact
    close(m["delta_energy_ev"], delta)
    error = work - delivered - delta
    relative = abs(error) / max(1e-8, positive, delivered, abs(delta))
    close(m["energy_error_ev"], error)
    close(m["energy_error_fraction"], relative)
    cost = positive + max(0.0, -delta)
    fraction = delivered / cost if cost > 1e-10 and done else None
    close(m["delivery_fraction"], fraction)
    power = delivered / source["ideal_work_ev"]
    close(m["work_vs_ideal"], power)
    ratio = -2 * b / a if abs(a / 2) > 1e-9 else None
    ideal = -sign * math.tau / TIME
    speed = b / (duration * ideal)
    late = (end[2] - interval["midpoint"][2]) / ((duration - dt * (n // 2)) * ideal)
    close(m["ratio_fraction"], ratio)
    close(m["throughput"], speed)
    close(m["late_throughput"], late)
    checks = dict(
        completed=done,
        ratio=ratio is not None and abs(ratio - 1) <= 0.05,
        throughput=0.8 <= speed <= 1.2,
        settled=0.9 <= late <= 1.1,
        support=force(peak) <= 8,
        clearance=m["min_r_over_sigma"] >= 0.68,
        phase=m["peak_phase_teeth"] <= 0.30,
        energy=relative <= 0.005
        and fraction is not None
        and 0 <= fraction <= 1 + 2 * relative + 1e-8,
    )
    reasons = [k for k, v in checks.items() if not v]
    if m["failures"] != reasons or m["admissible"] != (not reasons):
        raise ValueError("Changed interval grade")
    close(m["credit"], min(1.0, power) if not reasons else 0.0)
    data = dict(
        m,
        drive="torque",
        cold=first[0] == 0,
        pitch_ps=42,
        pitches=16,
        dt_ps=dt,
        requested_steps=source["requested_steps"],
        load_pn_nm=sign * 1070,
        follower_inertia_ev_ps2=source["follower_inertia_ev_ps2"],
        drag_ev_ps=source["drag_ev_ps"],
    )
    grade = seat.motion.g.single(data, moment, seat.CAP)
    return dict(**grade, status=status, rejected=reasons + (["supply"] if grade["blocked"] else []))


def check(source, angle, field, account, row, moment, previous=None):
    """Track absolute turns, velocities, contact energy and brake work across windows."""
    if set(row) != {"initial", "intervals", "trace"} or not re.fullmatch(
        r"[a-f0-9]{64}", row["trace"]
    ):
        raise ValueError("Invalid continuous record")
    first = row["initial"]
    boundary(first, source)
    if (
        first[0] != 0
        or first[1] != 0
        or any(first[3:6])
        or not 1 <= len(row["intervals"]) <= WINDOWS
    ):
        raise ValueError("Invalid start")
    close(first[13], angle)
    for i, j in ((6, 0), (12, 7)):
        if not math.isclose(first[i], field[j], abs_tol=1e-7, rel_tol=0):
            raise ValueError("Different setup contact")
    grades = []
    for i, segment in enumerate(row["intervals"]):
        if i and grades[-1]["status"] != "completed":
            raise ValueError("Restarted after failure")
        close(first[0], i * TIME)
        result = window(source, first, segment, moment)
        if not i:
            if previous is not None and any(
                previous["result"][k] != v for k, v in segment["result"].items()
            ):
                raise ValueError("Original launch changed")
            result = seat.adjusted(
                account,
                {**result, "rejected": [why for why in result["rejected"] if why != "supply"]},
            )
        grades.append(result)
        first = segment["end"]
    if len(grades) != WINDOWS and grades[-1]["status"] == "completed":
        raise ValueError("Missing later intervals")
    return grades


def passed(grades, limit):
    return len(grades) >= limit and all(g["ok"] for g in grades[:limit])


def compare(a, b):
    """Identifiers are position and command. A success must pass at both steps."""
    shared = a.keys() & b.keys()
    return {
        "gained": sorted(b.keys() - a.keys()),
        "lost": sorted(a.keys() - b.keys()),
        "shared": len(shared),
        "common_floor_before_pN_nm": min((a[k] for k in shared), default=None),
        "common_floor_after_pN_nm": min((b[k] for k in shared), default=None),
    }


def summarize(panel):
    """Count once per start. Require all three tested settings to count a tolerance pass."""
    keys = list(product(range(POS), COLD))
    if set(panel) != set(ANGLES) or any(
        set(steps) != set(PANELS) or any(set(group) != set(keys) for group in steps.values())
        for steps in panel.values()
    ):
        raise ValueError("Incomplete angle panel")
    out = {}
    all_passes = {}
    for method, by_step in panel.items():
        earlier = {}
        windows = []
        for i in range(1, WINDOWS + 1):
            separate = [{k for k in keys if passed(by_step[step][k], i)} for step in PANELS]
            common = set.intersection(*separate)
            good = {
                k: min(g["mean_torque_pN_nm"] for step in PANELS for g in by_step[step][k][:i])
                for k in sorted(common)
            }
            joint = [j for j in range(POS) if all((j, d) in good for d in COLD)]
            failures = Counter(
                reason
                for step in PANELS
                for k in keys
                if len(by_step[step][k]) >= i
                for reason in by_step[step][k][i - 1]["rejected"]
            )
            windows.append(
                dict(
                    passes=len(good),
                    by_step=dict(zip(PANELS, map(len, separate), strict=True)),
                    by_direction={d: sum((j, d) in good for j in range(POS)) for d in COLD},
                    both_directions=joint,
                    disagree=sorted(separate[0] ^ separate[1]),
                    newly_failed=sorted(earlier.keys() - good.keys())
                    if i > 1
                    else sorted(set(keys) - good.keys()),
                    reasons_across_both_steps=dict(failures),
                    floor_on_success_pN_nm=min(good.values(), default=None),
                    minimum_if_complete_pN_nm=min(good.values())
                    if len(good) == len(keys)
                    else None,
                )
            )
            earlier = good
        all_passes[method] = earlier
        out[method] = windows
    changed = {}
    tolerant = {}
    for c in ("middle", "nominal"):
        selections = [all_passes[k] for k, (name, _) in ANGLES.items() if name == c]
        current = {
            k: min(selection[k] for selection in selections)
            for k in keys
            if all(k in selection for selection in selections)
        }
        tolerant[c] = current
        changed[c] = dict(
            passes=len(current),
            both_directions=[j for j in range(POS) if all((j, d) in current for d in COLD)],
            differences_from_center=compare(all_passes[c], current),
            minimum_if_complete_pN_nm=min(current.values()) if len(current) == len(keys) else None,
        )
    return dict(
        through_window=out,
        sampled_tolerance=changed,
        unloaded_to_middle=compare(all_passes["unloaded"], all_passes["middle"]),
        middle_to_nominal=compare(all_passes["middle"], all_passes["nominal"]),
        middle_to_nominal_with_errors=compare(tolerant["middle"], tolerant["nominal"]),
    )
