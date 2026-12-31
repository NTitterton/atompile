"""Read the two shafts at a lower rate during launch, and test missing or late readings."""

from __future__ import annotations

import numpy as np

from atompile import sparse_feedback as rules

from . import startup_feedback as fast

f, gov, fb = fast.f, fast.governor, rules.fb


def equal_prefix(prefix, trace):
    """The final row of a prefix has no outgoing command."""
    if not np.array_equal(prefix[:, :-1], trace[: len(prefix), :-1]) or not np.array_equal(
        prefix[:-1, -1], trace[: len(prefix) - 1, -1]
    ):
        raise ValueError("Later commands changed an earlier measurement")


def ablated(mesh, source, params, name, stride, count):
    """Read only the state at a boundary, never a value from the coming interval.

    Reintegrating short prefixes avoids altering the autonomous controller or
    passing a partial solver state. Each prefix must survive exact replay.
    """
    rate = source["target_driver_rad_ps"]
    tape = np.full(count, fb.CAP)
    prefix = None
    lag = 1 if name == "delayed12" else 0
    for j in range(1, count - lag):
        trace = gov.integrate(mesh, params, j * stride, stride, tape[:j])
        if prefix is not None:
            equal_prefix(prefix, trace)
        prefix = trace
        if len(trace) != 1 + j * stride:
            break
        u = float(trace[-1, 3] / rate)
        v = float(trace[-1, 4] / (-0.5 * rate)) if lag else 0.0
        tape[j + lag] = fb.command(u, v)
    return prefix, tape


def drive(mesh, source, name, signal):
    dt = source["dt_ps"]
    n = source["requested_steps"]
    period = rules.width(name)
    stride = round(fb.INTERVAL / dt)
    hold = period * stride
    count = fb.SAMPLES // period
    if dt * stride != fb.INTERVAL or count * period != fb.SAMPLES or n * dt != fb.DURATION:
        raise ValueError("Controller does not fit the integration grid")
    params = fast.earlier.parameters(mesh, source)
    params[20:] = [fb.CAP, fb.CAP * fb.SPEED, fb.CAP * fb.RELATIVE]
    tape = np.full(n // stride, fb.CAP)
    prefix = None
    if name == "clock12":
        gains = rules.clock(signal)
    elif name in rules.LIVE:
        prefix = gov.integrate(mesh, params, hold * count, hold)
        gains = prefix[:-1:hold, -1]
    else:
        prefix, gains = ablated(mesh, source, params, name, hold, count)
    tape[: len(gains) * period] = np.repeat(gains, period)
    trace = gov.integrate(mesh, params, n, stride, tape)
    if prefix is not None:
        equal_prefix(prefix, trace)
    if trace[-1, -1] != 0 or np.any(trace[:, 14:17]):
        raise ValueError("Changed final state or moving support")
    return trace, tape


def measure(rig, case, step, source, signal, reverse=False):
    mode = f.mode(step)
    f.rows.check(rig, case, mode, "torque", source)
    pair, mount, req = f.rows.setup(rig, case, mode)
    mesh, *_ = f.rows.duty.prepare(pair, mount, req)
    names = rules.PROFILES
    results = {}
    for name in names[::-1] if reverse else names:
        trace, tape = drive(mesh, source, name, signal)
        row = fast.record(trace, tape, "frozen", source)
        rules.check(name, source, row, signal)
        results[name] = row
        del trace
    return {name: results[name] for name in names}
