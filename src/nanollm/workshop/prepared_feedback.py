"""Run the startup controller once, then remain at full torque through all windows."""

from __future__ import annotations

import numpy as np

from atompile import prepared_feedback as api

from . import shaft_spacing as mechanics
from . import sparse_feedback as slow

fast, gov, fb = slow.fast, slow.gov, api.fb
drive = mechanics.drive


def integrate(mesh, source, control, signal):
    dt, n = source["dt_ps"], source["requested_steps"]
    stride = round(fb.INTERVAL / dt)
    if dt not in (0.005, 0.00125) or stride * dt != fb.INTERVAL or n * dt != fb.DURATION:
        raise ValueError("Unexpected integration interval")
    params = fast.earlier.parameters(mesh, source)
    params[20:] = [fb.CAP, fb.CAP * fb.SPEED, fb.CAP * fb.RELATIVE]
    count = n * api.base.WINDOWS
    tape = np.full(count // stride, fb.CAP)
    prefix = None
    if control == "clock12":
        tape[: fb.SAMPLES] = np.repeat(api.sparse.clock(signal), api.sparse.width(control))
    elif control in ("live", "every12"):
        period = 1 if control == "live" else api.sparse.width(control)
        hold = period * stride
        prefix = gov.integrate(mesh, params, fb.SAMPLES * stride, hold)
        # A terminal sample is not an outgoing command. A stop within
        # a block still consumes the command that started that block.
        gains = prefix[:-1:hold, -1]
        tape[: len(gains) * period] = np.repeat(gains, period)
    elif control != api.BASELINE:
        raise ValueError("Unknown controller")
    trace = gov.integrate(mesh, params, count, stride, tape)
    if prefix is not None:
        slow.equal_prefix(prefix, trace)
    if (
        trace[-1, -1]
        or np.any(trace[:, 14:17])
        or np.any(trace[fb.SAMPLES * stride : -1, -1] != fb.CAP)
    ):
        raise ValueError("Changed fixed support or command after cutoff")
    return trace, tape


def record(trace, tape, source):
    if len(trace) == 1:
        early = dict(
            initial=trace[0, :14].tolist(), intervals=[], trace=gov.signature(trace[0, :14])
        )
        return early, early
    # Never score the varying first interval using constant-torque work.
    # For later intervals the standard mechanical ledger is exact.
    full = drive.record(trace[:, :14], source)
    n = source["requested_steps"]
    stride = round(fb.INTERVAL / source["dt_ps"])
    first = trace[: n + 1].copy()
    first[-1, -1] = 0.0
    head = fast.record(first, tape[: n // stride], "frozen", source)
    return dict(
        initial=full["initial"],
        startup=head,
        boundary=full["intervals"][0]["end"],
        later=full["intervals"][1:],
        trace=full["trace"],
        commands=gov.signature(trace[:-1:stride, -1]),
    ), full


def solve(mesh, source, setting, control, signal):
    if setting[0] is None:
        return None, None
    src = dict(source, initial_phase_teeth=setting[0])
    trace, tape = integrate(mesh, src, control, signal)
    return record(trace, tape, src)
