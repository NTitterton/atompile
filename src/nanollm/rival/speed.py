"""Recover variation in the follower's angular rate from the rigid drive's work balance.

Only for the prescribed input, one follower and linear viscous load in gears.dynamics.
A cold launch includes the initial ramp. Each velocity here is an angle increment
divided by the full step, not the end-of-step velocity after a torque kick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.mechanics import EV_TO_PN_NM


@dataclass(frozen=True)
class Work:
    travel_rad: float
    mean_rad_ps: float
    supply_ev: float
    steady_ev: float
    variation_ev: float
    load_ev: float
    relative_rms: float
    returned_ev: float
    stored_ev: float
    residual_ev: float


def coefficient(moment, drag, dt):
    """For full step angle h, the damping stage absorbs coefficient * h² / dt."""
    if any(not (math.isfinite(x) and x > 0) for x in (moment, drag, dt)):
        raise ValueError("Expected positive inertia, drag and timestep")
    # Stable even if exp(-drag * dt / moment) rounds to one.
    return 2 * moment / dt * math.tanh(0.5 * drag * dt / moment)


def settings(row, rotor):
    if row.get("status") != "completed" or row.get("admissible") is not True:
        raise ValueError("Expected a completed and admissible prescribed drive")
    dt = row["dt_ps"]
    time = row["elapsed_ps"]
    pitches = row["requested_pitches"]
    pitch = row["pitch_ps"]
    load = row["load_pn_nm"]
    if (
        type(row["cold_start"]) is not bool
        or any(
            not (math.isfinite(v) and v > 0)
            for v in (
                row["steps"],
                pitch,
                pitches,
                dt,
                time,
                row["ratio_fraction"],
                row["load_work_ev"],
            )
        )
        or not math.isfinite(load)
        or not load
        or not math.isclose(time, (pitches + 0.5 * row["cold_start"]) * pitch, rel_tol=1e-11)
        or not math.isclose(time, row["steps"] * dt, rel_tol=1e-11)
    ):
        raise ValueError("Expected a completed and admissible prescribed drive")
    moment = rotor.inertia * INERTIA_CONVERSION
    drag = abs(load / EV_TO_PN_NM) * pitch / rotor.period
    travel = -math.copysign(row["ratio_fraction"] * pitches * rotor.period, load)
    return dt, time, travel, coefficient(moment, drag, dt)


def breakdown(row, rotor):
    """Split measured brake work into the constant-rate lower bound and excess."""
    _, time, travel, k = settings(row, rotor)
    work = row["load_work_ev"]
    positive, net, delta, error = (
        row[k] for k in ("positive_work_ev", "net_work_ev", "delta_energy_ev", "energy_error_ev")
    )
    if (
        not all(map(math.isfinite, (positive, net, delta, error)))
        or positive < 0
        or positive + 1e-9 < net
        or not math.isclose(net - work - delta, error, abs_tol=1e-10)
    ):
        raise ValueError("Inconsistent motor balance")
    supply = positive + max(-delta, 0.0)
    if not (0 < supply < math.inf) or not math.isclose(
        work / supply, row["delivery_fraction"], rel_tol=1e-8, abs_tol=1e-10
    ):
        raise ValueError("Inconsistent energy readings")
    steady = k * travel**2 / time
    if work < steady and not math.isclose(work, steady, rel_tol=1e-9):
        raise ValueError("Work below the uniform rate bound")
    excess = max(work - steady, 0.0)
    return Work(
        travel,
        travel / time,
        supply,
        steady,
        excess,
        work,
        math.sqrt(excess / steady),
        positive - net,
        max(0.0, delta),
        error,
    )


def crosscheck(row, rotor, angles):
    """Independently measure mean and variance from every step of the output angle."""
    w = breakdown(row, rotor)
    dt, _, _, k = settings(row, rotor)
    beta = np.asarray(angles, dtype=np.float64)
    if beta.shape != (row["steps"] + 1,) or not np.isfinite(beta).all():
        raise ValueError("Use every follower angle, including the start")
    v = np.diff(beta) / dt
    mean = float(v.mean())
    if mean == 0:
        raise ValueError("Missing output rotation")
    absolute = {
        "mean_rad_ps": abs(mean - w.mean_rad_ps),
        "relative_rms": abs(float(v.std()) / abs(mean) - w.relative_rms),
        "load_ev": abs(float((v**2).sum()) * k * dt - w.load_ev),
        "variation_ev": abs(float(((v - mean) ** 2).sum()) * k * dt - w.variation_ev),
    }
    if absolute["mean_rad_ps"] > 1e-10 or max(absolute.values()) > 2e-7:
        raise ValueError("Disagreement with the full integrated motion")
    return absolute
