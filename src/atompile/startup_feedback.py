"""Test speed feedback during startup against fixed commands under the same torque bound."""

from __future__ import annotations

import math
import re

from . import torque_rise as rise

start, grid, motion = rise.start, rise.grid, rise.motion
PRIMARY, COLD = start.TRANSFER, start.COLD
NAMES = (PRIMARY, *start.CONTROLS)
MOTOR, LOAD, DURATION, INTERVAL = rise.MOTOR, rise.LOAD, rise.DURATION, rise.INTERVAL
EV, close = rise.EV, rise.close
TRAIN = (start.PRIMARY, 0, "5fs", "cold_reverse")
PROFILES = ("step", "live", "frozen", "mean", "reversed")
ATTEMPTS = len(NAMES) * motion.POSITIONS * len(motion.PANELS) * len(COLD) * len(PROFILES)
CAP = 1.5
PIN = "5f3f84284aeeed64d3cf488e95f8e9ce6c62f9550d2d43ecab97e547ac7749a5"
SPEED = 0.0
RELATIVE = 1.0
CUTOFF = 84
SAMPLES = int(CUTOFF / INTERVAL)


def validate(cfg):
    if (
        cfg["version"] != "startup-feedback-1"
        or cfg["primary"] != PRIMARY
        or tuple(cfg["development_start"]) != TRAIN
        or cfg["pilot_sites"] != [[0, COLD[1]], [0, COLD[0]], [2, COLD[0]]]
        or tuple(cfg["drawings"]) != NAMES
        or tuple(cfg["methods"]) != PROFILES
        or cfg["speed"] != SPEED
        or cfg["relative"] != RELATIVE
        or cfg["feedback_ps"] != CUTOFF
        or cfg["interval_ps"] != INTERVAL
        or cfg["duration_ps"] != DURATION
        or cfg["motor_pN_nm"] != MOTOR
        or cfg["brake_pN_nm"] != LOAD
        or cfg["steps_fs"] != [5, 1.25]
        or tuple(cfg["starts"]) != COLD
        or cfg["attempts"] != ATTEMPTS
        or cfg["repeats"] != 1
        or cfg["primary_contrast"] != ["live", "step"]
    ):
        raise ValueError("Changed startup comparison")


def command(u, v):
    """Capped motor at the selected shaft speeds, in the kernel's gain units."""
    if not all(map(motion.g.brake.real, (u, v))):
        raise ValueError("Invalid shaft speed")
    raw = CAP + CAP * SPEED * (1 - u) + CAP * RELATIVE * (v - u)
    if not math.isfinite(raw):
        raise ValueError("Nonfinite command")
    return min(CAP, max(0.0, raw))


def fixed(name, signal):
    if name == "live":
        return None
    if len(signal) != SAMPLES or any(
        not motion.g.brake.real(x) or not 0 <= x <= CAP for x in signal
    ):
        raise ValueError("Invalid development sequence")
    if name not in PROFILES:
        raise ValueError("Unknown startup method")
    if name == "step":
        return (CAP,) * SAMPLES
    if name == "frozen":
        return tuple(signal)
    if name == "reversed":
        return tuple(reversed(signal))
    return (math.fsum(signal) / SAMPLES,) * SAMPLES


def blocks(dt, n):
    """Hold each startup decision for half a picosecond, then hold full torque."""
    if dt not in (0.005, 0.00125) or type(n) is not int or not 1 <= n <= round(DURATION / dt):
        raise ValueError("Unexpected integration grid")
    stride = round(INTERVAL / dt)
    end = SAMPLES * stride
    intervals = [(i, min(i + stride, n)) for i in range(0, min(n, end), stride)]
    if n > end:
        intervals.append((end, n))
    return intervals


def account(name, signal, dt, n, travel):
    """Recover the controller, work and impulse from raw readings and directional travel."""
    tape = fixed(name, signal)
    pieces = blocks(dt, n)
    if len(travel) != len(pieces):
        raise ValueError("Wrong number of decisions")
    signed, net, positive, steps = [], [], [], []
    for i, ((a, b), state) in enumerate(zip(pieces, travel, strict=True)):
        if len(state) != 5 or not all(map(motion.g.brake.real, state)):
            raise ValueError("Invalid command record")
        u, v, g, dx, back = state
        if not 0 <= g <= CAP or min(dx, back) < 0 or i == 0 and (u != 0 or v != 0):
            raise ValueError("Changed start, torque cap or travel")
        expected = CAP if i == SAMPLES else (command(u, v) if tape is None else tape[i])
        if (tape is not None or i == SAMPLES) and g != expected or abs(g - expected) > 5e-13:
            raise ValueError("Command disagrees with shaft readings")
        fraction = g / CAP
        signed.append(dx - back)
        net.append(fraction * (dx - back))
        positive.append(fraction * dx)
        steps.append(fraction * (b - a))
    return dict(
        advance_rad=math.fsum(signed),
        input_eV=MOTOR / EV * math.fsum(net),
        positive_eV=MOTOR / EV * math.fsum(positive),
        impulse_pN_nm_ps=MOTOR * dt * math.fsum(steps),
    )


# Keep the scoring and grading checks parallel to the published, hash-pinned
# torque_rise protocol. Only the travel ledger can depend on shaft observations.
def check(name, original, row, signal):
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
    ledger = account(name, signal, dt, n, row["travel"])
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
        live_vs_frozen=grid.parents.compare(methods["frozen"], methods["live"]),
        frozen_vs_mean=grid.parents.compare(methods["mean"], methods["frozen"]),
        frozen_vs_reversed=grid.parents.compare(methods["reversed"], methods["frozen"]),
    )


def diagnostics(rows):
    """Report peak forces and timing even on runs that the original rules rejected."""
    if len(rows) != 32:
        raise ValueError("Need 32 signed starts")
    return {
        name: dict(
            impulse_mean_pN_nm_ps=math.fsum(r[name]["impulse_pN_nm_ps"] for r in rows) / len(rows),
            input_mean_eV=math.fsum(r[name]["result"]["positive_work_ev"] for r in rows)
            / len(rows),
            output_mean_eV=math.fsum(r[name]["result"]["load_work_ev"] for r in rows) / len(rows),
            failure_counts={
                key: sum(key in r[name]["result"]["failures"] for r in rows)
                for key in sorted({k for r in rows for k in r[name]["result"]["failures"]})
            },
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
