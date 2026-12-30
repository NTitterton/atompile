"""Minimize at fixed progress between two unloaded gear geometries."""

from __future__ import annotations

import numpy as np

from atompile import shape_change as shape
from nanollm.gears import stationary

from . import sector_forces as model


class Plane:
    """Remove the forbidden component in both physical and transformed coordinates.

    If T maps optimizer steps to physical displacements, the normal in the
    optimizer coordinates is T.T @ d. Projecting on both sides preserves
    the adjoint relation and removes one search direction.
    """

    def __init__(self, metric, direction):
        self.metric = metric
        self.unit = unit(direction)
        self.normal = unit(metric.pull(self.unit))

    def project(self, v):
        return v - self.unit * float(v @ self.unit)

    def tangent(self, v):
        return v - self.normal * float(v @ self.normal)

    def step(self, displacement):
        return self.project(self.metric.step(self.tangent(displacement)))

    def pull(self, gradient):
        return self.tangent(self.metric.pull(self.project(gradient)))


def unit(d):
    if d.ndim != 1 or d.dtype != np.float64:
        raise ValueError("Expected a double precision direction")
    length = float(np.linalg.norm(d))
    if not np.isfinite(length) or length < 1e-15:
        raise ValueError("Degenerate normal")
    return d / length


def knot(compute, frame, metric, a, b, index):
    """Independently minimize one slice. All arguments here are in solver order."""
    if type(index) is not int or not 1 <= index < shape.INTERVALS:
        raise ValueError("Expected an interior point")
    if any(
        y.shape != frame.x.shape or not np.array_equal(y[frame.hub], frame.x[frame.hub])
        for y in (a, b)
    ):
        raise ValueError("The original fixed sites must coincide")
    start = shape.blend(a, b, index / shape.INTERVALS)
    mobile = ~frame.hub
    d = (b - a)[mobile].ravel()
    restricted = Plane(metric, d)

    def allowed(x):
        distance = float(restricted.unit @ (x[mobile] - start[mobile]).ravel())
        if abs(distance) > shape.AXIS * float(np.linalg.norm(d)):
            raise ValueError("Escaped progress plane")
        energy, force = compute(x)
        result = force.copy()
        result[mobile] = restricted.project(force[mobile].ravel()).reshape(-1, 3)
        return energy, result

    coarse, y, _, _ = stationary.solve(allowed, start, frame.hub, restricted, target=0.0004)
    pos, projected, info = model.refine(allowed, frame, restricted, y, target=shape.FORCE)
    energy, internal = compute(pos)
    if (
        not np.isfinite(energy)
        or not np.isfinite(internal).all()
        or not np.allclose(
            restricted.project(internal[mobile].ravel()),
            projected[mobile].ravel(),
            rtol=0,
            atol=1e-8,
        )
    ):
        raise ValueError("Invalid projected force")
    return pos, energy, internal, dict(coarse=coarse, refine=info)
