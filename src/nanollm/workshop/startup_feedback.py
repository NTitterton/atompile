"""Sample shaft speeds during startup, then release the controller at the cutoff."""

from __future__ import annotations

import math

import numpy as np

from atompile import startup_feedback as rules
from nanollm.transmission import governor, torque

from . import five_loads as f
from . import start_angle as seat
from . import torque_rise as earlier


def drive(mesh, source, name, signal):
    """Replay the observed prefix unchanged before handing off to the full motor.

    The existing engine accepts either a schedule or active feedback throughout.
    Determine the prefix with feedback, run the original initial value problem
    again using those actions and check every observation before the handoff.
    """
    dt = source["dt_ps"]
    n = source["requested_steps"]
    stride = round(rules.INTERVAL / dt)
    if dt * stride != rules.INTERVAL or n * dt != rules.DURATION:
        raise ValueError("Unexpected command timing")
    params = earlier.parameters(mesh, source)
    params[20:] = [rules.CAP, rules.CAP * rules.SPEED, rules.CAP * rules.RELATIVE]
    initial = rules.fixed(name, signal)
    prefix = None
    tape = np.full(n // stride, rules.CAP)
    if initial is None:
        prefix = governor.integrate(mesh, params, rules.SAMPLES * stride, stride)
        observed = prefix[:-1:stride, -1]
        tape[: len(observed)] = observed
    else:
        tape[: len(initial)] = initial
    trace = governor.integrate(mesh, params, n, stride, tape)
    if prefix is not None and (
        not np.array_equal(prefix[:, :-1], trace[: len(prefix), :-1])
        or not np.array_equal(prefix[:-1, -1], trace[: len(prefix) - 1, -1])
    ):
        raise ValueError("Replaying the speed readings changed the prefix")
    if trace[-1, -1] != 0 or np.any(trace[:, 14:17]):
        raise ValueError("Changed final state or moving support")
    return trace, tape


def travel(trace, source):
    sign = math.copysign(1, source["torque_pn_nm"])
    rate = source["target_driver_rad_ps"]
    dx = sign * np.diff(trace[:, 1])
    return [
        [
            float(trace[i, 3] / rate),
            float(trace[i, 4] / (-rate * 0.5)),
            float(trace[i, -1]),
            float(np.maximum(0, dx[i:j]).sum()),
            float(np.maximum(0, -dx[i:j]).sum()),
        ]
        for i, j in rules.blocks(source["dt_ps"], len(dx))
    ]


def record(trace, tape, name, source):
    cfg = dict(
        source,
        gain=rules.CAP,
        stroke_angstrom=1.0,
        spring_ev_a2=0.0,
        damping_ev_ps_a2=0.0,
        mass_ev_ps2_a2=1.0,
        controller=dict(
            interval_ps=rules.INTERVAL,
            speed=rules.CAP * rules.SPEED,
            relative=rules.CAP * rules.RELATIVE,
        ),
        bias_torque_pn_nm=source["torque_pn_nm"],
        profile_sha256=governor.signature(tape),
    )
    met = governor.metrics(trace, cfg, tape)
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
        travel=travel(trace, source),
        impulse_pN_nm_ps=rules.MOTOR * source["dt_ps"] * float((trace[:-1, -1] / rules.CAP).sum()),
        trace=governor.signature(trace),
        peak=seat.signature(trace, dict(**old, initial_phase_teeth=source["initial_phase_teeth"])),
        end=dict(
            driver_rad_ps=float(trace[-1, 3]),
            follower_rad_ps=float(trace[-1, 4]),
            contact_eV=float(trace[-1, 6]),
            mid_follower_turns=float((trace[n // 2, 2] - trace[0, 2]) / math.tau),
        ),
    )


def measure(rig, case, step, source, signal, reverse=False):
    mode = f.mode(step)
    f.rows.check(rig, case, mode, "torque", source)
    pair, mount, req = f.rows.setup(rig, case, mode)
    mesh, *_ = f.rows.duty.prepare(pair, mount, req)
    names = tuple(rules.PROFILES)
    results = {}
    for name in names[::-1] if reverse else names:
        trace, tape = drive(mesh, source, name, signal)
        row = record(trace, tape, name, source)
        rules.check(name, source, row, signal)
        results[name] = row
        del trace
    return {name: results[name] for name in names}
