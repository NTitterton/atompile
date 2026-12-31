"""Assemble the requested contacts and moments, then run the original motor."""

from __future__ import annotations

import hashlib

import numpy as np

from atompile import shaft_spacing as study
from nanollm.gears.parts import Mesh

from . import prepared_launch as baseline

drive = baseline.drive
seat = study.base.seat


def assemble(raw, final, part):
    """In the two crossed controls, choose the inertial pair independently."""
    a, b = study.PARTS[part]
    geometry = Mesh((final if a else raw).driver, (final if b else raw).follower)
    mass = {"moments-only": final, "coordinates-only": raw}.get(part, geometry)
    return geometry, mass


def scan(mesh, clock, gap, methods):
    """Solve fresh equilibria at this separation even for the nominal release."""
    if type(gap) is not float or gap not in study.SPANS:
        raise ValueError("Unregistered shaft spacing")
    levels, missing = baseline.seats.angles(mesh, gap, -5.75, clock, 1.0)
    eq = [levels[k] for k in seat.LEVELS]
    targets = study.prior.angles(eq, 0.0)
    arcs = {}
    for name in methods:
        target = targets[name]
        if target is None or target.hex() in arcs:
            continue
        path = np.linspace(levels[0], target, seat.SAMPLES)
        arcs[target.hex()] = mesh.contacts(mesh.poses(0, clock + path, gap, -5.75)).tolist()
    return dict(equilibria=eq, missing=missing, paths=arcs)


def inspect(scan, methods):
    eq, missing, arcs = scan["equilibria"], scan["missing"], scan["paths"]
    if (
        set(scan) != {"equilibria", "missing", "paths"}
        or {str(k) for k, q in zip(seat.LEVELS, eq, strict=True) if q is None} != set(missing)
        or not set(missing.values()) <= set(baseline.seats.duty.UNSEATED)
    ):
        raise ValueError("Unexpected seat solver output")
    target = study.prior.angles(eq, 0.0)
    if set(arcs) != {target[k].hex() for k in methods if target[k] is not None}:
        raise ValueError("Different setup paths")
    if len({tuple(v[0]) for v in arcs.values()}) > 1:
        raise ValueError("Different neutral contacts")
    choices = {}
    for k in methods:
        theta = target[k]
        field = arcs[theta.hex()] if theta is not None else None
        prep = seat.preparation(eq[0], theta, field)
        choices[k] = (theta, field[-1] if field is not None else None, prep)
    return choices


def request(inertial, source, clock, gap):
    if type(gap) is not float or gap not in study.SPANS:
        raise ValueError("Unregistered center distance")
    # Starting angle is supplied per trajectory by drive.integrate. A separate
    # mass pair here changes only the two inertias and viscous decay factor.
    params = baseline.control(inertial, source, clock, 0.0)
    params["span_angstrom"] = gap
    return params


def measure(mesh, source, choices, reverse):
    rows = {}
    for name in reversed(choices) if reverse else choices:
        theta = choices[name][0]
        if theta is None:
            rows[name] = None
            continue
        trace = drive.integrate(mesh, source, theta)
        if len(trace) == 1:
            rows[name] = dict(
                initial=trace[0].tolist(),
                intervals=[],
                trace=hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
            )
        else:
            rows[name] = drive.record(trace, source)
        del trace
    return {name: rows[name] for name in choices}


def audit(rows, source, choices, moment):
    if set(rows) != set(choices):
        raise ValueError("Missing release or unexpected setting")
    out = {}
    for m, choice in choices.items():
        grades = study.prior.score(rows[m], choice, source, moment)
        out[m] = study.assessment(rows[m], grades)
    return out
