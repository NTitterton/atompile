"""Integrate continuously and audit the joins without reinitializing either rotor."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from atompile import angle_tolerance as rules
from nanollm.transmission import torque

from . import five_loads as f
from .torque_rise import parameters


def arcs(rig, case, equilibria):
    """Sample the arc once for each distinct drawing and position."""
    pair, mount, req = f.rows.setup(rig, case, f.mode(rules.PANELS[0]))
    mesh, span, axial, clock = f.rows.duty.prepare(pair, mount, req)
    phases = rules.settings(equilibria)
    paths = {}
    for method, angle in phases.items():
        sweep = np.linspace(phases["unloaded"], angle, rules.seat.SAMPLES)
        field = mesh.contacts(mesh.poses(0, clock + sweep, span, axial), scale=req.scale)
        paths[method] = field.tolist()
    return paths


def inspect(equilibria, paths):
    if set(paths) != set(rules.ANGLES):
        raise ValueError("Incomplete paths")
    phases = rules.settings(equilibria)
    prep = {}
    for method, angle in phases.items():
        arc = paths[method]
        if arc[0] != paths["unloaded"][0]:
            raise ValueError("Different initial position")
        account = rules.seat.preparation(phases["unloaded"], angle, arc)
        prep[method] = (angle, arc[-1], account)
    return prep


def integrate(mesh, source, phase):
    # The first 14 parameters are exactly the fixed-shaft integrator's layout.
    params = parameters(mesh, source)[:14]
    params[6] = phase
    return torque.integrate(mesh, params, source["requested_steps"] * rules.WINDOWS)


def record(trace, source):
    """Only elapsed time and the brake work counter use a local origin in metrics."""
    length = source["requested_steps"]
    sign = math.copysign(1, source["torque_pn_nm"])
    intervals = []
    if len(trace) < 2 or len(trace) > rules.WINDOWS * length + 1:
        raise ValueError("Invalid trajectory length")
    for i in range(0, len(trace) - 1, length):
        rows = trace[i : i + length + 1]
        n = len(rows) - 1
        local = rows.copy()
        local[:, 0] -= rows[0, 0]
        local[:, 5] -= rows[0, 5]
        metrics = torque.metrics(local, source)
        q = rows[:, 7:10]
        peak = int(np.argmax(q[:, 0] ** 2 + q[:, 1] ** 2 + q[:, 2] ** 2))
        intervals.append(
            dict(
                peak=rows[peak].tolist(),
                end=rows[-1].tolist(),
                midpoint=rows[n // 2].tolist(),
                fastest=rows[int(np.argmax(np.abs(rows[:, 3])))].tolist(),
                largest_phase=rows[int(np.argmax(np.abs(rows[:, 13])))].tolist(),
                closest=rows[int(np.argmin(rows[:, 12]))].tolist(),
                backward_rad=float(np.maximum(0, -sign * np.diff(rows[:, 1])).sum()),
                result=metrics,
            )
        )
        del local
    return dict(
        initial=trace[0].tolist(),
        intervals=intervals,
        trace=hashlib.sha256(np.ascontiguousarray(trace, dtype="<f8")).hexdigest(),
    )


def measure(rig, case, step, original, choices, reverse=False):
    source = original["unloaded"]["result"]
    mode = f.mode(step)
    f.rows.check(rig, case, mode, "torque", source)
    pair, mount, req = f.rows.setup(rig, case, mode)
    mesh, *_ = f.rows.duty.prepare(pair, mount, req)
    order = tuple(rules.ANGLES)
    rows = {}
    for name in order[::-1] if reverse else order:
        angle, contact, account = choices[name]
        trace = integrate(mesh, source, angle)
        row = record(trace, source)
        del trace
        rules.check(source, angle, contact, account, row, mesh.follower.inertia, original.get(name))
        rows[name] = row
    return {name: rows[name] for name in order}
