"""Mechanical equilibrium of two deformable gears on parallel shafts.

The input hub is fixed. The other hub has one angular coordinate. Give *all*
follower sites the rotation of that coordinate in addition to their elastic
displacements. Its conjugate force is then the moment on the whole follower.
No elastic or angular penalty is added to the interatomic energy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, sparse

from nanollm.gears import parts
from nanollm.mechanics import EV_TO_PN_NM

from . import sector_metric

SCALE = 64.0
MAX_ROTATION = 0.08
REFINE_RADIUS = 0.012
TARGET = 1e-6
MAX_MOMENT = 0.01


@dataclass(frozen=True)
class Rotor:
    z: np.ndarray
    x: np.ndarray
    bonds: np.ndarray
    hub: np.ndarray


def rotor(part, axis, bonds):
    z = part.numbers
    x = part.xyz - axis
    hub = (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)
    if not hub.any() or hub.all() or not np.isfinite(x).all():
        raise ValueError("Missing hub or free sites")
    return Rotor(z, x, bonds, hub)


def moment(x, f):
    return float(x[:, 0] @ f[:, 1] - x[:, 1] @ f[:, 0])


@dataclass(frozen=True)
class Fixture:
    """State vector = free Cartesian displacements in each frame, then radians."""

    driver: Rotor
    follower: Rotor
    axis: np.ndarray

    @classmethod
    def build(cls, mesh, pose):
        a, b = mesh.place(pose)
        axis = np.asarray([pose[2], 0.0, pose[3]])
        return cls(rotor(a, 0.0, mesh.driver.bonds), rotor(b, axis, mesh.follower.bonds), axis)

    @property
    def n(self):
        return len(self.driver.z)

    @property
    def hub(self):
        return np.r_[self.driver.hub, self.follower.hub]

    def zeros(self):
        return np.zeros(3 * np.count_nonzero(~self.hub) + 1, dtype=np.float64)

    def positions(self, q):
        if q.shape != (3 * np.count_nonzero(~self.hub) + 1,) or not np.isfinite(q).all():
            raise ValueError("Invalid state")
        x = np.vstack((self.driver.x, self.follower.x))
        x[~self.hub] += q[:-1].reshape(-1, 3)
        x[self.n :] = parts.rotate(x[self.n :], q[-1]) + self.axis
        return x

    def gradient(self, q, x, f, load):
        """d(U - load * angle)/dq. Load here is in eV/rad."""
        if x.shape != f.shape or not np.isfinite(f).all() or not math.isfinite(load):
            raise ValueError("Invalid load or gradient")
        n = self.n
        result = np.empty_like(q, dtype=np.float64)
        g = -f
        g[n:] = parts.rotate(g[n:], -q[-1])
        result[:-1] = g[~self.hub].ravel()
        result[-1] = -moment(x[n:] - self.axis, f[n:]) - load
        return result


def driver_metric(frame):
    """Use the intact S8 graph, whose tube has three-coordinate carbon.

    The Sectors fixture is for a fully saturated H16. Keep its input
    contract unchanged and check the S8 connectivity separately.
    """
    z = frame.z
    if len(z) != 4518:
        return sector_metric.metric(frame)
    u, v = frame.bonds.T
    graph = sparse.coo_matrix((np.ones(len(u)), (u, v)), shape=(len(z), len(z))).tocsr()
    graph += graph.T
    degree = graph.getnnz(axis=1)
    if (
        not np.isin(z, [1, 6]).all()
        or (z == 1).sum() != 1358
        or (degree[z == 1] != 1).any()
        or (degree == 3).sum() != 864
        or not np.isin(degree[z == 6], [3, 4]).all()
        or graph.diagonal().any()
        or np.max(graph.data) != 1
        or sparse.csgraph.connected_components(graph, directed=False, return_labels=False) != 1
    ):
        raise ValueError("Expected intact driver connectivity")
    outer = (graph @ graph).astype(bool).astype(float)
    outer.setdiag(0)
    outer -= outer.multiply(graph)
    outer.eliminate_zeros()
    a, b = sparse.triu(outer, k=1).nonzero()
    ix = np.lexsort((b, a))
    family = np.column_stack((a[ix], b[ix]))
    free = np.repeat(~frame.hub, 3)
    first = sector_metric.rigidity(frame.x, frame.bonds)[:, free]
    second = sector_metric.rigidity(frame.x, family)[:, free]
    iso = sector_metric.stationary.springs(frame.x, frame.bonds, [], frame.hub)
    return sector_metric.stationary.Transform(
        (28 * (first.T @ first) + 4 * (second.T @ second) + 0.01 * iso).tocsc()
    )


class Change:
    """Separate positive-definite metrics for the gears and a scalar angular scale."""

    def __init__(self, system):
        self.a = driver_metric(system.driver)
        self.b = sector_metric.metric(system.follower)
        self.n = 3 * np.count_nonzero(~system.driver.hub)

    def step(self, p):
        n = self.n
        return np.r_[self.a.step(p[:n]), self.b.step(p[n:-1]), p[-1] / SCALE]

    def pull(self, g):
        n = self.n
        return np.r_[self.a.pull(g[:n]), self.b.pull(g[n:-1]), g[-1] / SCALE]


def converged(g, goal=TARGET):
    return bool(np.linalg.norm(g[:-1]) <= goal and abs(g[-1]) * EV_TO_PN_NM <= MAX_MOMENT)


class Potential:
    def __init__(self, compute, fixture, load_pN_nm):
        if not math.isfinite(load_pN_nm) or abs(load_pN_nm) > 1000:
            raise ValueError("Load outside the calibrated range")
        self.fixture = fixture
        self.load = load_pN_nm / EV_TO_PN_NM
        self.compute = compute
        self.calls = 0

    def __call__(self, q):
        x = self.fixture.positions(q)
        energy, f = self.compute(x)
        if not math.isfinite(energy):
            raise ValueError("Non-finite potential")
        self.calls += 1
        return float(energy - self.load * q[-1]), self.fixture.gradient(q, x, f, self.load)


def move_norm(step, fixture):
    """Include the rotation of the outermost sites in a conservative bound."""
    r = fixture.follower.x
    radius = float(np.max(np.linalg.norm(r[:, :2], axis=1))) + 6
    return float(np.max(np.abs(step[:-1]))) + radius * abs(float(step[-1]))


def refine(potential, change, start, limit=512):
    """Solve for a small residual once changes of energy approach roundoff."""
    initial = potential.calls
    q = start.copy()
    energy, g = potential(q)
    h = change.pull(g)
    d = -h
    status = "iteration limit"
    count = 0
    while not converged(g) and count < limit:
        slope = float(h @ d)
        if count % 72 == 0 or slope >= 0:
            d = -h
            slope = -float(h @ h)
        step = change.step(d)
        norm = move_norm(step, potential.fixture)
        if not math.isfinite(norm) or norm <= 0:
            status = "no direction"
            break
        delta = 1e-6 / norm
        _, ahead = potential(q + delta * step)
        curvature = float((ahead - g) @ step) / delta
        if not math.isfinite(curvature) or curvature <= 0:
            status = "nonpositive curvature"
            break
        candidate = q + (-slope / curvature) * step
        if (
            move_norm(candidate - start, potential.fixture) > REFINE_RADIUS
            or abs(candidate[-1]) >= MAX_ROTATION
        ):
            status = "out of range"
            break
        new, grad = potential(candidate)
        if new > energy + 2e-7:
            status = "uphill"
            break
        h2 = change.pull(grad)
        d = -h2 + max(0.0, float(h2 @ (h2 - h) / (h @ h))) * d
        q, h, g, energy = candidate, h2, grad, new
        count += 1
    return q, dict(
        evaluations=potential.calls - initial,
        steps=count,
        finish="tolerance" if converged(g) else status,
        mobile_eV_A=float(np.linalg.norm(g[:-1])),
        torque_error_pN_nm=abs(float(g[-1])) * EV_TO_PN_NM,
    )


def minimize(compute, fixture, change, load_pN_nm, *, maxiter=1200):
    """Optimize from the seated drawing, keeping both shafts fixed in space."""
    state = fixture.zeros()
    objective = Potential(compute, fixture, load_pN_nm)
    first, _ = objective(state)
    best = None
    current = None

    def fun(z):
        nonlocal current, best
        q = change.step(z)
        e, g = objective(q)
        current = (q, e, g)
        if best is None or e < best[1]:
            best = current
        return e - first, change.pull(g)

    def stop(z):
        if converged(current[2], goal=0.0004):
            raise StopIteration

    bounds = np.full_like(state, np.inf)
    bounds[-1] = MAX_ROTATION * SCALE
    answer = optimize.minimize(
        fun,
        state,
        method="L-BFGS-B",
        jac=True,
        callback=stop,
        bounds=optimize.Bounds(-bounds, bounds),
        options=dict(maxiter=maxiter, maxls=36, maxcor=16, ftol=2e-15, gtol=1e-7),
    )
    q, low, grad = best
    coarse = dict(
        steps=int(answer.nit),
        evaluations=int(answer.nfev),
        finish=str(answer.message),
        mobile_eV_A=float(np.linalg.norm(grad[:-1])),
        torque_error_pN_nm=abs(float(grad[-1])) * EV_TO_PN_NM,
        drop_eV=first - low,
    )
    final, report = refine(objective, change, q)
    last, g = objective(final)
    if last > low + 5e-7 or abs(final[-1]) > MAX_ROTATION + 1e-12:
        raise ValueError("Unstable final refinement")
    stats = dict(
        coarse=coarse,
        refine=report,
        initial_eV=first,
        drop_eV=first - last,
        turn_rad=float(final[-1]),
        evaluations=objective.calls,
        solved=converged(g) and abs(float(final[-1])) < MAX_ROTATION - 1e-8,
    )
    return final, stats
