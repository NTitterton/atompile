"""An isolated rim rotating under a specified torque.

The outer sites move together by one angle. The shaft stays fixed. The
other Cartesian coordinates are independent degrees of freedom. Neither
the graph displacement nor the conditioning metric contributes energy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from nanollm.gears import parts, stationary
from nanollm.mechanics import EV_TO_PN_NM

from . import body_response as b

MAX_RADIANS = math.radians(0.5)
SCALE = 200.0
MAX_ITER = 1200
REFINE_ITER = 320


def moment(points, forces):
    return float(np.sum(points[:, 0] * forces[:, 1] - points[:, 1] * forces[:, 0]))


def field(fields):
    z, x, bonds, hub, rim = fields
    sites, a, c = b.edges(z, bonds)
    _, shift = b.response(x[sites], a, c, hub[sites], rim[sites])
    guide = np.zeros_like(x)
    guide[sites] = shift
    # Give a mobile hydrogen the same first-order displacement as its carbon.
    # All three of its Cartesian coordinates remain variables.
    links = np.vstack([bonds, bonds[:, ::-1]])
    u, v = links[z[links[:, 0]] == 1].T
    if not np.array_equal(np.sort(u), np.flatnonzero(z == 1)) or not (z[v] == 6).all():
        raise ValueError("Unexpected hydrogen connections")
    guide[u] = guide[v]
    free = ~(hub | rim)
    metric = stationary.Transform(stationary.springs(x, bonds, [], hub | rim))
    return Coordinates(x, free, rim, guide[free], metric)


@dataclass
class Coordinates:
    x: np.ndarray
    free: np.ndarray
    rim: np.ndarray
    guide: np.ndarray
    metric: object

    def __post_init__(self):
        n = len(self.x)
        if (
            self.x.shape != (n, 3)
            or not np.isfinite(self.x).all()
            or any(
                q.shape != (n,) or q.dtype != np.bool_ or not q.any() for q in (self.free, self.rim)
            )
            or (self.rim & self.free).any()
            or (self.rim | self.free).all()
            or self.guide.shape != (self.free.sum(), 3)
            or not np.isfinite(self.guide).all()
        ):
            raise ValueError("Invalid sites or displacement field")

    def zeros(self):
        return np.zeros(int(self.free.sum()) * 3 + 1)

    def position(self, variables):
        angle = float(variables[-1]) / SCALE
        if abs(angle) > MAX_RADIANS or not np.isfinite(variables).all():
            raise ValueError("Outside small-rotation fixture")
        y = self.x.copy()
        y[self.free] += self.metric.step(variables[:-1]).reshape(-1, 3) + self.guide * angle
        y[self.rim] = parts.rotate(self.x[self.rim], angle)
        return angle, y

    def gradient(self, forces, applied, reaction):
        cart = -forces[self.free]
        # reaction is dU/dtheta with interior coordinates held constant.
        # The guide adds a chain rule term for the simultaneous interior motion.
        angular = (reaction - applied + np.sum(cart * self.guide)) / SCALE
        return np.r_[self.metric.pull(cart.ravel()), angular]


@dataclass
class Point:
    q: np.ndarray
    angle: float
    y: np.ndarray
    energy: float
    force: np.ndarray
    potential: float
    gradient: np.ndarray
    residual: float
    imbalance: float

    def close(self, force, torque):
        return self.residual <= force and abs(self.imbalance) * EV_TO_PN_NM <= torque


def at(frame, compute, q, applied):
    angle, y = frame.position(q)
    energy, f = compute(y)
    if f.shape != frame.x.shape or not np.isfinite(f).all() or not math.isfinite(energy):
        raise ValueError("Invalid force or energy")
    reaction = -moment(y[frame.rim], f[frame.rim])
    return Point(
        q.copy(),
        angle,
        y,
        energy,
        f,
        energy - applied * angle,
        frame.gradient(f, applied, reaction),
        float(np.linalg.norm(f[frame.free])),
        reaction - applied,
    )


def equilibrate(frame, compute, initial, load, force, torque):
    """Continue from the preceding coordinates, including on unloading."""
    if (
        not all(math.isfinite(x) for x in (load, force, torque))
        or abs(load) > 1000
        or not 0 < force <= 0.0005
        or not 0 < torque <= 1
    ):
        raise ValueError("Invalid torque or tolerance")
    applied = load / EV_TO_PN_NM
    count = 0

    def sample(q):
        nonlocal count
        count += 1
        return at(frame, compute, q, applied)

    best = current = sample(initial)
    start = best.potential

    def objective(q):
        nonlocal current, best
        current = sample(q)
        if current.potential < best.potential:
            best = current
        return current.potential, current.gradient

    def stop(q):
        if current.close(0.0005, 2.0):
            raise StopIteration

    bounds = [(None, None)] * (len(initial) - 1) + [(-SCALE * MAX_RADIANS, SCALE * MAX_RADIANS)]
    result = minimize(
        objective,
        initial.copy(),
        method="L-BFGS-B",
        jac=True,
        callback=stop,
        bounds=bounds,
        options=dict(maxiter=MAX_ITER, maxls=36, maxcor=16, ftol=2e-15, gtol=1.0e-9),
    )
    coarse = best
    state = coarse
    direction = -state.gradient
    reason = "iteration limit"
    steps = 0
    # Resolve the last small displacements with differences of gradients.
    # The total potential can lose the precision needed for a line search.
    for i in range(REFINE_ITER):
        if state.close(force * 0.75, torque * 0.75):
            reason = "tolerance"
            break
        if i % 50 == 0 or direction @ state.gradient >= 0:
            direction = -state.gradient
        size = max(
            abs(direction[-1]) * 60 / SCALE,
            float(
                np.max(
                    np.abs(
                        frame.metric.step(direction[:-1]).reshape(-1, 3)
                        + frame.guide * direction[-1] / SCALE
                    )
                )
            ),
        )
        if size <= 0 or not math.isfinite(size):
            reason = "bad direction"
            break
        delta = 1.0e-6 / size
        probe = state.q + delta * direction
        if abs(probe[-1]) >= SCALE * MAX_RADIANS:
            reason = "angle bound"
            break
        near = sample(probe)
        curvature = float(direction @ (near.gradient - state.gradient) / delta)
        if curvature <= 0 or not math.isfinite(curvature):
            reason = "bad local curvature"
            break
        step = float(-(direction @ state.gradient) / curvature)
        next_q = state.q + step * direction
        if abs(next_q[-1]) >= SCALE * MAX_RADIANS:
            reason = "angle bound"
            break
        trial = sample(next_q)
        if (
            trial.potential > state.potential + 2.0e-7
            or float(np.max(np.abs(trial.y - coarse.y))) > 0.005
        ):
            reason = "outside local region"
            break
        g = state.gradient
        h = trial.gradient
        beta = max(0.0, float(h @ (h - g) / (g @ g)))
        direction = -h + beta * direction
        state = trial
        steps += 1
    return state, dict(
        criterion=str(result.message),
        iterations=int(result.nit),
        evaluations=count,
        finish=reason,
        refinements=steps,
        initial_potential_eV=start,
        drop_eV=start - state.potential,
        coarse_norm_eV_A=coarse.residual,
        coarse_imbalance_pN_nm=coarse.imbalance * EV_TO_PN_NM,
    )
