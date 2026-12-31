"""Drive a rigid pair from rest with a prescribed motor schedule.

The existing governor kernel supports a fixed shaft when the spring is zero.
Keep the original brake. Compare its unit command against the earlier constant
torque solver before accepting the variable-command records.
"""

from __future__ import annotations

import math

import numpy as np

from atompile import torque_rise as rules
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import governor, torque

from . import five_loads as f
from . import start_angle as seat


def parameters(mesh, source):
    """Use the exact order and decay convention of the original torque drive."""
    if not source["cold"] or source["gain"] != 1.0 or source["ratio"] != 0.5:
        raise ValueError("Expected the original cold pair")
    dt = source["dt_ps"]
    ib = source["follower_inertia_ev_ps2"]
    p = mesh.follower.period
    rate = source["target_driver_rad_ps"]
    # The translation variables and their positive unit mass and stroke are
    # unused when k=0. Verify that position, speed and heat remain zero.
    return [
        source["span_angstrom"],
        source["axial_angstrom"],
        source["request"]["scale"],
        mesh.driver.period,
        p,
        math.pi + p * (source["clock"] + 0.5),
        source["initial_phase_teeth"],
        dt,
        source["driver_inertia_ev_ps2"],
        ib,
        math.exp(-dt * source["drag_ev_ps"] / ib),
        source["torque_pn_nm"] / EV_TO_PN_NM,
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1.0,
        rate,
        -0.5 * rate,
        1.0,
        0.0,
        0.0,
    ]


def drive(mesh, source, name):
    """Use the same gain for both kicks. Keep the full trace only until scoring."""
    dt = source["dt_ps"]
    n = source["requested_steps"]
    tape = np.asarray(rules.sequence(name), dtype=np.float64)
    stride = round(rules.INTERVAL / dt)
    if dt * stride != rules.INTERVAL or n != stride * len(tape):
        raise ValueError("Unexpected command timing")
    params = parameters(mesh, source)
    trace = governor.integrate(mesh, params, n, stride, tape)
    if (
        not np.array_equal(trace[:-1, -1], np.repeat(tape, stride)[: len(trace) - 1])
        or trace[-1, -1] != 0
        or np.any(trace[:, 14:17])
    ):
        raise ValueError("Changed motor command or shaft support")
    return trace


def travel(trace, name, source):
    """Archive only positive and negative turns at each distinct gain, in radians."""
    sign = math.copysign(1, source["torque_pn_nm"])
    dx = sign * np.diff(trace[:, 1])
    return [
        [float(np.maximum(0, dx[i:j]).sum()), float(np.maximum(0, -dx[i:j]).sum())]
        for _, i, j in rules.pieces(name, source["dt_ps"], len(dx))
    ]


def record(trace, name, source):
    cfg = dict(
        source,
        stroke_angstrom=1.0,
        spring_ev_a2=0.0,
        damping_ev_ps_a2=0.0,
        mass_ev_ps2_a2=1.0,
        controller=dict(interval_ps=rules.INTERVAL, speed=0.0, relative=0.0),
        bias_torque_pn_nm=source["torque_pn_nm"],
        profile_sha256=governor.signature(rules.sequence(name)),
    )
    met = governor.metrics(trace, cfg, rules.sequence(name))
    # Reuse exactly the old geometry checks. The energy terms on a varying
    # command must come from signed command times actual motion at each step.
    old = torque.metrics(trace[:, :14], source)
    if name == "step" and any(old[k] != source[k] for k in old):
        raise ValueError("Unit command disagrees with the original solver")
    adjusted = {
        "positive_work_ev",
        "net_work_ev",
        "energy_error_ev",
        "energy_error_fraction",
        "delivery_fraction",
        "admissible",
        "failures",
        "credit",
    }
    for key, value in old.items():
        if key in adjusted and name != "step":
            continue
        if type(value) is float:
            rules.close(value, met[key])
        elif met[key] != value:
            raise ValueError("Different mechanical checks")
    if name != "step":
        old.update({k: met[k] for k in adjusted})
    n = old["steps"]
    return dict(
        result=old,
        travel=travel(trace, name, source),
        impulse_pN_nm_ps=rules.MOTOR * source["dt_ps"] * float(trace[:-1, -1].sum()),
        trace=governor.signature(trace),
        peak=seat.signature(trace, dict(**old, initial_phase_teeth=source["initial_phase_teeth"])),
        end=dict(
            driver_rad_ps=float(trace[-1, 3]),
            follower_rad_ps=float(trace[-1, 4]),
            contact_eV=float(trace[-1, 6]),
            mid_follower_turns=float((trace[n // 2, 2] - trace[0, 2]) / math.tau),
        ),
    )


def measure(rig, case, step, source, reverse=False):
    mode = f.mode(step)
    f.rows.check(rig, case, mode, "torque", source)
    pair, mount, req = f.rows.setup(rig, case, mode)
    mesh, *_ = f.rows.duty.prepare(pair, mount, req)
    names = tuple(rules.PROFILES)
    results = {}
    for name in names[::-1] if reverse else names:
        trace = drive(mesh, source, name)
        row = record(trace, name, source)
        rules.check(name, source, row)
        results[name] = row
        del trace
    return {name: results[name] for name in names}
