"""Recover average brake torque and work due to speed variations on a rigid S8–H16.

The drag update is exponential between equal half-angle drifts. These identities
apply to the archived solver, including the first half-pitch of a speed ramp.
All angles below are oriented so intended output motion has positive speed.
"""

from __future__ import annotations

import math

EV_TO_PN_NM = 160.2176634
EV_PER_PS_TO_NW = 160.2176634
DA_A2_TO_EV_PS2 = 1.66053906892e-27 * 1.0e4 / 1.602176634e-19
PITCH_RAD = math.pi / 8


def real(x):
    return type(x) in (float, int) and math.isfinite(x)


def components(*, inertia_ev_ps2, drag_ev_ps, step_ps, steps, advance_rad, work_eV):
    """Exact discrete decomposition given net angle and total drag work.

    The uniform part is the work for the same net motion at constant rate.
    The remainder includes acceleration as well as oscillations. Neither is
    a measurement of internal friction or a check of admissibility.
    """
    if (
        not all(real(a) and a > 0 for a in (step_ps, inertia_ev_ps2, drag_ev_ps))
        or type(steps) is not int
        or not 0 < steps <= 5_000_000
        or not real(advance_rad)
        or not real(work_eV)
        or work_eV < 0
    ):
        raise ValueError("Invalid brake input")
    duration = step_ps * steps
    decay = math.exp(-step_ps * drag_ev_ps / inertia_ev_ps2)
    if not 0 <= decay < 1:
        raise ValueError("Unresolved drag update")
    # Delta theta = (1+decay) h v/2. Divide lost momentum by this angle.
    effective = 2 * inertia_ev_ps2 * (1.0 - decay) / (step_ps * (1.0 + decay))
    mean = advance_rad / duration
    torque = effective * mean
    uniform = torque * advance_rad
    if (
        not all(map(math.isfinite, (duration, effective, mean, torque, uniform)))
        or effective <= 0
        or uniform > work_eV + max(1e-10, 5.0e-8 * work_eV)
    ):
        raise ValueError("Drag work below the uniform-speed bound")
    # Clamp only roundoff at the constant-speed boundary.
    uniform = min(work_eV, uniform)
    variable = work_eV - uniform
    return dict(
        mean_speed_rad_ps=mean,
        mean_torque_pN_nm=torque * EV_TO_PN_NM,
        power_nW=EV_PER_PS_TO_NW * work_eV / duration,
        uniform_eV=uniform,
        variable_eV=variable,
        variable_share=variable / work_eV if work_eV else None,
        rms_deviation_rad_ps=math.sqrt(variable / (effective * duration)),
    )


def measurement(r, *, moment_da_a2=None):
    """Read a completed AtomPile two-drive measurements row.

    Supply the follower moment about the shaft for the speed drive. Steady
    torque rows already include it in eV ps². Keep pass labels separate.
    """
    if r["drive"] not in ("speed", "torque") or type(r["cold"]) is not bool:
        raise ValueError("Unknown drive")
    pitch, load, dt, n, pitches = [
        r[k] for k in ("pitch_ps", "load_pn_nm", "dt_ps", "steps", "pitches")
    ]
    if (
        not real(pitch)
        or not 0 < pitch <= 500
        or not real(load)
        or not 0 < abs(load) <= 100000
        or not real(dt)
        or not 0 < dt <= 0.05
        or type(n) is not int
        or not 0 < n <= 5_000_000
        or type(pitches) is not int
        or not 1 <= pitches <= 500
        or r["status"] != "completed"
        or n != r["requested_steps"]
    ):
        raise ValueError("Expected a completed S8–H16 launch")
    target = PITCH_RAD / pitch
    drag = abs(load / EV_TO_PN_NM / target)

    def agrees(a, b):
        return real(a) and math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)

    if r["drive"] == "torque":
        inertia = r["follower_inertia_ev_ps2"]
        if (
            not real(r["follower_turns"])
            or not agrees(r["drag_ev_ps"], drag)
            or not real(inertia)
            or inertia <= 0
        ):
            raise ValueError("Inconsistent brake or shaft")
        if moment_da_a2 is not None and (
            not real(moment_da_a2) or not agrees(inertia, moment_da_a2 * DA_A2_TO_EV_PS2)
        ):
            raise ValueError("Different inertia")
        angle = -math.copysign(math.tau, load) * r["follower_turns"]
        total = pitch * pitches
        if not agrees(r["throughput"], angle / (total * target)):
            raise ValueError("Inconsistent signed travel")
    else:
        if not real(moment_da_a2) or moment_da_a2 <= 0 or not real(r["ratio_fraction"]):
            raise ValueError("Missing follower inertia or ratio")
        inertia = moment_da_a2 * DA_A2_TO_EV_PS2
        total = pitch * (pitches + 0.5 * r["cold"])
        angle = PITCH_RAD * pitches * r["ratio_fraction"]
    if not agrees(r["elapsed_ps"], total) or not agrees(n * dt, total):
        raise ValueError("Different duration")
    return components(
        inertia_ev_ps2=inertia,
        drag_ev_ps=drag,
        step_ps=dt,
        steps=n,
        advance_rad=angle,
        work_eV=r["load_work_ev"],
    )
