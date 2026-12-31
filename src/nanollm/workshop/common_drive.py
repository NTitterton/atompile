"""Drive the archived and original S8–H16 drawings through the same fixed supports."""

from __future__ import annotations

import numpy as np

from atompile import common_drive as api
from nanollm.gears import duty, dynamics

from . import prepared_feedback as history
from . import prepared_launch as base

control = api.control
fb = control.fb


def mount(pair, prior, reference, case, step, span, shift):
    """Use the original change of coordinates before evaluating both moments."""
    mesh, _, _, clock = base.setup(reference, case, step)
    if (mesh.driver.teeth, mesh.follower.teeth) != (8, 16) or mesh.follower is not pair.follower:
        raise ValueError("Expected S8 and the registered follower")
    src = base.control(mesh, prior, clock, 0.0)
    # Copy only the physical inputs. In particular, do not bring over the
    # outcome, prior phase, extrema or identity of any reference gear.
    result = {
        k: src[k]
        for k in (
            "version",
            "cold",
            "pitches",
            "ratio",
            "gain",
            "dt_ps",
            "requested_steps",
            "torque_pn_nm",
            "clock",
            "driver_inertia_ev_ps2",
            "follower_inertia_ev_ps2",
            "target_driver_rad_ps",
            "drag_ev_ps",
            "ideal_work_ev",
        )
    }
    request = {k: src["request"][k] for k in ("support_nn", "scale", "loads")}
    return mesh, dict(result, span_angstrom=span, axial_angstrom=shift, request=request)


def equilibrium(mesh, source):
    span, shift, clock = (source[k] for k in ("span_angstrom", "axial_angstrom", "clock"))
    try:
        theta = dynamics.initialize(mesh, span, shift, clock, 0.0, 1.0)
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        return dict(angle=None, field=None, error=str(exc))
    field = mesh.contacts(mesh.poses(0, clock + theta, span, shift), scale=1.0)
    return dict(angle=theta, field=field.tolist(), error=None)


def inspect(raw):
    if set(raw) != {"angle", "field", "error"}:
        raise ValueError("Unexpected release fields")
    theta, field, error = (raw[k] for k in ("angle", "field", "error"))
    if theta is None:
        if field is not None or error not in duty.UNSEATED:
            raise ValueError("Unexplained missing seat")
        arc = None
    else:
        if (
            error is not None
            or not isinstance(field, list)
            or len(field) != 8
            or not all(map(api.base.real, field))
        ):
            raise ValueError("Incomplete release observation")
        # There is no imposed change in phase. The setup arc has zero length.
        arc = [field] * api.base.seat.SAMPLES
    return theta, field, api.base.seat.preparation(theta, theta, arc)


def drive(mesh, src, method, windows):
    if method not in ("every2", "step") or windows not in (1, api.base.WINDOWS):
        raise ValueError("Unregistered controller or duration")
    if method == "step" and windows == api.base.WINDOWS:
        return history.integrate(mesh, src, method, None)
    dt, n = src["dt_ps"], src["requested_steps"]
    stride = round(fb.INTERVAL / dt)
    count = n * windows
    if dt not in (0.005, 0.00125) or dt * stride != fb.INTERVAL or n * dt != fb.DURATION:
        raise ValueError("Different controller clock")
    params = history.fast.earlier.parameters(mesh, src)
    params[20:] = [fb.CAP, fb.CAP * fb.SPEED, fb.CAP * fb.RELATIVE]
    tape = np.full(count // stride, fb.CAP)
    prefix = None
    if method == "every2":
        period = control.sparse.width(method)
        hold = period * stride
        prefix = history.gov.integrate(mesh, params, fb.SAMPLES * stride, hold)
        gains = prefix[:-1:hold, -1]
        tape[: len(gains) * period] = np.repeat(gains, period)
    trace = history.gov.integrate(mesh, params, count, stride, tape)
    if prefix is not None:
        history.slow.equal_prefix(prefix, trace)
    if (
        trace[-1, -1]
        or np.any(trace[:, 14:17])
        or np.any(trace[fb.SAMPLES * stride : -1, -1] != fb.CAP)
    ):
        raise ValueError("Shifted a shaft or changed the post-startup drive")
    return trace, tape


def solve(mesh, source, seat, method, windows):
    if seat[0] is None:
        return None
    src = dict(source, initial_phase_teeth=seat[0])
    trace, tape = drive(mesh, src, method, windows)
    row, _ = history.record(trace, tape, src)
    return row


def dimensions(mesh, span, shift):
    """Swept box of atom centers in angstrom, independent of launch sign."""
    a, b = mesh.driver, mesh.follower
    z = np.r_[a.atoms.xyz[:, 2], b.atoms.xyz[:, 2] + shift]
    width = max(a.radius, span + b.radius) - min(-a.radius, span - b.radius)
    return [float(width), float(2 * max(a.radius, b.radius)), float(np.ptp(z))]


def equality(row, other):
    """Test the complete controlled prefix against a shorter, separate run."""
    if row is None or other is None or "intervals" in row or "intervals" in other:
        return row == other
    return all(row[k] == other[k] for k in ("initial", "startup", "boundary"))
