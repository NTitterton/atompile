"""Compare fixed motor commands from the same cold gear positions.

Both time steps use the same command durations. The energy audit uses only
total forward and backward travel during each distinct applied torque.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from itertools import pairwise

from . import start_angle as start

PIN = "75e03d2af3b683bdccce678d6cbfc864999422eb650c84a07700b5b13b7aa5fe"
motion = start.motion
grid = start.grid
MOTOR = 535
LOAD = 1070
DURATION = 672
INTERVAL = 0.5
PRIMARY = start.TRANSFER
NAMES = start.NAMES
COLD = start.COLD
PROFILES = {
    "step": (0, 0),
    "wait21": (21, 0),
    "rise42": (0, 42),
    "rise21": (0, 21),
    "rise84": (0, 84),
}
ATTEMPTS = len(NAMES) * motion.POSITIONS * len(motion.PANELS) * len(COLD) * len(PROFILES)
EV = motion.g.brake.EV_TO_PN_NM


@lru_cache
def sequence(name):
    """Constant torque on each half-picosecond, signed by the motor at launch."""
    if name not in PROFILES:
        raise ValueError("Unknown torque schedule")
    wait, rise = PROFILES[name]
    return tuple(
        0.0 if t < wait else (t - wait) / rise if t < wait + rise else 1.0
        for t in ((i + 0.5) * INTERVAL for i in range(int(DURATION / INTERVAL)))
    )


def validate(cfg):
    if (
        cfg["version"] != "torque-rise-1"
        or (cfg["primary"], *cfg["controls"]) != (PRIMARY, start.PRIMARY, *start.CONTROLS)
        or [cfg[k] for k in ("baseline", "candidate", "matched")] != ["step", "rise42", "wait21"]
        or cfg["profiles_ps"] != {k: dict(wait=a, rise=b) for k, (a, b) in PROFILES.items()}
        or cfg["interval_ps"] != INTERVAL
        or cfg["duration_ps"] != DURATION
        or cfg["torque_pN_nm"] != MOTOR
        or cfg["nominal_pN_nm"] != LOAD
        or tuple(cfg["starts"]) != COLD
        or cfg["steps_fs"] != [5, 1.25]
        or cfg["attempts"] != ATTEMPTS
        or cfg["repeats"] != 1
        or math.fsum(sequence("rise42")) != math.fsum(sequence("wait21"))
    ):
        raise ValueError("Unexpected torque comparison")


@lru_cache
def intervals(name, dt):
    if dt not in (0.005, 0.00125):
        raise ValueError("Unrecognized step")
    stride = int(INTERVAL / dt)
    if stride * dt != INTERVAL:
        raise ValueError("Command interval is not an integer number of steps")
    out = []
    # Keep the entire late, constant plateau in one entry.
    for i, value in enumerate(sequence(name)):
        if not out or value != out[-1][0]:
            out.append((value, stride * i))
    return tuple(out)


@lru_cache
def pieces(name, dt, steps):
    """For a stopped trajectory count only completed integration intervals."""
    if type(steps) is not int or not 0 <= steps <= int(DURATION / dt):
        raise ValueError("Invalid start duration")
    active = [(v, i) for v, i in intervals(name, dt) if i < steps]
    return tuple((v, i, j) for (v, i), (_, j) in pairwise([*active, (0, steps)]))


def close(a, b):
    if a is None or b is None:
        if a is not b:
            raise ValueError("Missing reading")
    elif (
        not motion.g.brake.real(a)
        or not motion.g.brake.real(b)
        or not math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)
    ):
        raise ValueError(f"Inconsistent reading {a} vs {b}")


def account(name, dt, n, travel):
    """Angles are in radians, positive in the commanded direction for either shaft sign."""
    blocks = pieces(name, dt, n)
    if len(travel) != len(blocks):
        raise ValueError("Missing travel during a command")
    if any(
        len(pair) != 2 or any(not motion.g.brake.real(x) or x < 0 for x in pair) for pair in travel
    ):
        raise ValueError("Invalid directional travel")
    factors = [v for v, i, j in blocks]
    signed = [x - y for x, y in travel]
    torque = MOTOR / EV
    return dict(
        advance_rad=math.fsum(signed),
        input_eV=torque * math.fsum(v * d for v, d in zip(factors, signed, strict=True)),
        positive_eV=torque * math.fsum(v * x for v, (x, _) in zip(factors, travel, strict=True)),
        impulse_pN_nm_ps=MOTOR * dt * math.fsum((j - i) * v for v, i, j in blocks),
    )


def check(name, original, row):
    """Recompute the launch decision from the scalar record and the travel account."""
    if set(row) != {
        "result",
        "travel",
        "peak",
        "trace",
        "impulse_pN_nm_ps",
        "end",
    } or not re.fullmatch("[a-f0-9]{64}", row["trace"]):
        raise ValueError("Expected one complete torque record")
    result = row["result"]
    if result["status"] not in ("completed", "slipped", "collision"):
        raise ValueError("Invalid termination")
    dt = original["dt_ps"]
    n = result["steps"]
    ledger = account(name, dt, n, row["travel"])
    sign = math.copysign(1, original["torque_pn_nm"])
    if (
        not original["cold"]
        or abs(original["torque_pn_nm"]) != MOTOR
        or original["requested_steps"] * dt != DURATION
        or original["request"]["loads"] != [sign * LOAD]
        or original["request"]["support_nn"] != 8
        or type(result["admissible"]) is not bool
        or any(type(v) is float and not math.isfinite(v) for v in result.values())
    ):
        raise ValueError("Different launch or an invalid reading")
    t = dt * n
    close(result["elapsed_ps"], t)
    close(row["impulse_pN_nm_ps"], ledger["impulse_pN_nm_ps"])
    close(result["driver_turns"] * sign * math.tau, ledger["advance_rad"])
    net, positive = ledger["input_eV"], ledger["positive_eV"]
    close(result["net_work_ev"], net)
    close(result["positive_work_ev"], positive)
    peak = row["peak"]
    if (
        set(peak) != {"step", "time_ps", "initial_eV", "initial_gap", "peak_gap"}
        or type(peak["step"]) is not int
        or not 0 <= peak["step"] <= n
        or peak["time_ps"] != dt * peak["step"]
        or not all(motion.g.brake.real(x) for x in peak.values())
        or min(peak["peak_gap"], peak["initial_gap"]) < result["min_r_over_sigma"]
        or min(
            result["peak_reaction_nn"],
            result["peak_phase_teeth"],
            result["min_r_over_sigma"],
            result["load_work_ev"],
        )
        < 0
        or result["peak_phase_teeth"] + 1e-12 < abs(original["initial_phase_teeth"])
    ):
        raise ValueError("Wrong initial state or peak")
    end = row["end"]
    if set(end) != {"driver_rad_ps", "follower_rad_ps", "contact_eV", "mid_follower_turns"}:
        raise ValueError("Incomplete endpoint")
    for part in ("driver", "follower"):
        close(
            result[f"delta_{part}_ev"],
            original[f"{part}_inertia_ev_ps2"] * end[part + "_rad_ps"] ** 2 / 2,
        )
    close(result["delta_contact_ev"], end["contact_eV"] - peak["initial_eV"])
    delta = result["delta_energy_ev"]
    close(
        delta,
        math.fsum(result[k] for k in ("delta_driver_ev", "delta_follower_ev", "delta_contact_ev")),
    )
    delivered = result["load_work_ev"]
    residual = net - delivered - delta
    relative = abs(residual) / max(1e-8, positive, delivered, abs(delta))
    close(result["energy_error_ev"], residual)
    close(result["energy_error_fraction"], relative)
    power = delivered / original["ideal_work_ev"]
    close(result["work_vs_ideal"], power)
    status = (
        "slipped"
        if result["peak_phase_teeth"] > 0.45
        else "collision"
        if result["min_r_over_sigma"] < 0.62
        else "completed"
    )
    done = status == "completed"
    if status != result["status"] or done and t != DURATION:
        raise ValueError("Inconsistent stop")
    spent = positive + max(0, -delta)
    fraction = delivered / spent if spent > 1e-10 and done else None
    close(result["delivery_fraction"], fraction)
    a, b = result["driver_turns"], result["follower_turns"]
    ratio = -2 * b / a if abs(a * math.pi) > 1e-9 else None
    u = -sign * 16 * 42 * b / t if n else None
    late = -sign * 16 * 42 * (b - end["mid_follower_turns"]) / (t - dt * (n // 2)) if n else None
    close(result["ratio_fraction"], ratio)
    close(result["throughput"], u)
    close(result["late_throughput"], late)
    checks = dict(
        completed=done,
        ratio=ratio is not None and abs(ratio - 1) <= 0.05,
        throughput=u is not None and 0.8 <= u <= 1.2,
        settled=late is not None and 0.9 <= late <= 1.1,
        support=result["peak_reaction_nn"] <= 8,
        clearance=result["min_r_over_sigma"] >= 0.68,
        phase=result["peak_phase_teeth"] <= 0.30,
        energy=relative <= 0.005
        and fraction is not None
        and 0 <= fraction <= 1 + 2 * relative + 1e-8,
    )
    reasons = [k for k, ok in checks.items() if not ok]
    if reasons != result["failures"] or result["admissible"] != (not reasons):
        raise ValueError("Wrong mechanical decision")
    close(result["credit"], min(1.0, power) if not reasons else 0.0)
    fields = dict(
        **result,
        drive="torque",
        cold=True,
        pitch_ps=42,
        pitches=16,
        dt_ps=dt,
        requested_steps=original["requested_steps"],
        load_pn_nm=sign * LOAD,
        follower_inertia_ev_ps2=original["follower_inertia_ev_ps2"],
        drag_ev_ps=original["drag_ev_ps"],
    )
    # The brake relation depends only on output motion, inertia and drag.
    grade = motion.g.single(fields, None, start.CAP)
    return dict(**grade, status=status, rejected=reasons)


def grade(original, methods):
    """Grade 32 paired cold starts per method plus the same 96 older measurements."""
    grid.launches.matched(original)
    keys = set(start.indices())
    if set(methods) != set(PROFILES) or any(
        set(table) != set(motion.PANELS) or any(set(v) != keys for v in table.values())
        for table in methods.values()
    ):
        raise ValueError("Incomplete schedule or launch grid")
    for step, rows in methods["step"].items():
        if any(original[step][k] != v for k, v in rows.items()):
            raise ValueError("Original constant torque result changed")
    result = {}
    for name, rows in methods.items():
        both = {p: {**original[p], **rows[p]} for p in motion.PANELS}
        cold = motion.describe(rows)
        overall = motion.describe(both)
        torque = motion.describe(motion.service(both, "torque"))
        passed = motion.successful(*(rows[p] for p in motion.PANELS))
        result[name] = dict(
            cold=cold,
            two_way=[j for j, count in enumerate(cold["by_pair"]) if count == 2],
            by_direction={s: sum(k[-1] == s for k in passed) for s in COLD},
            torque_starts=torque["passing_both"],
            torque_floor_pN_nm=torque["guaranteed_pN_nm"],
            passing=overall["passing_both"],
            floor_pN_nm=overall["guaranteed_pN_nm"],
            qualifies=overall["all_pass"],
        )
    return dict(
        methods=result,
        versus_step={
            k: grid.parents.compare(methods["step"], v) for k, v in methods.items() if k != "step"
        },
        equal_impulse=grid.parents.compare(methods["wait21"], methods["rise42"]),
    )


def diagnostics(rows):
    """Report peak forces and timing even on runs that the original rules rejected."""
    if len(rows) != 32:
        raise ValueError("Need 32 signed starts")
    return {
        name: dict(
            first_42ps=sum(r[name]["peak"]["time_ps"] <= 42 for r in rows),
            support_miss_first_42ps=sum(
                r[name]["peak"]["time_ps"] <= 42 and "support" in r[name]["result"]["failures"]
                for r in rows
            ),
            peak_nN=max(r[name]["result"]["peak_reaction_nn"] for r in rows),
            min_gap=min(r[name]["result"]["min_r_over_sigma"] for r in rows),
            max_energy_error=max(r[name]["result"]["energy_error_fraction"] for r in rows),
            min_throughput=min(
                (
                    r[name]["result"]["throughput"]
                    for r in rows
                    if r[name]["result"]["status"] == "completed"
                ),
                default=None,
            ),
        )
        for name in PROFILES
    }
