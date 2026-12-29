"""A free rim under constant Cartesian forces at fixed carbon sites.

The load vector is defined once in the unrelaxed reference geometry. Its
axial moment there is one. A deflection is the work-conjugate displacement,
which need not be a rigid rotation. The instantaneous moment is measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nanollm.gears import stationary
from nanollm.mechanics import EV_TO_PN_NM

from . import sectors


@dataclass
class Fixture:
    z: np.ndarray
    x: np.ndarray
    bonds: np.ndarray
    hub: np.ndarray
    load: np.ndarray
    order: np.ndarray

    @classmethod
    def build(cls, rotor, j):
        if type(j) is not int or not 0 <= j < 8:
            raise ValueError("Expected one of the eight physical sectors")
        z = rotor.atoms.numbers
        x = rotor.atoms.xyz
        sites = z == 6
        hub = (sectors.radii(x) <= sectors.spring.INNER) & sites
        if not hub.any() or not np.isin(z, [1, 6]).all():
            raise ValueError("Missing carbon hub or unexpected element")
        load = np.zeros_like(x, dtype=float)
        _, f = sectors.loads(x[sites], shifted=False)
        load[sites] = f[:, :, j]
        order = np.r_[np.flatnonzero(hub), np.flatnonzero(~hub)]
        bonds = np.argsort(order)[rotor.bonds]
        return cls(z[order], x[order], bonds, hub[order], load[order], order)

    def metric(self):
        return stationary.Transform(stationary.springs(self.x, self.bonds, [], self.hub))

    def external(self, nominal):
        if type(nominal) not in (float, int) or not math.isfinite(nominal) or abs(nominal) > 1000:
            raise ValueError("Invalid nominal torque")
        return self.load * (nominal / EV_TO_PN_NM)

    def shift(self, y, base):
        return float(np.sum(self.load * (y - base)))


def norm(v):
    return float(np.linalg.norm(v))


def departure(a, b):
    return float(np.max(np.linalg.norm(a - b, axis=1)))


def applied(compute, start, external):
    """The constant term fixes the reference of the external potential."""

    def at(y):
        energy, f = compute(y)
        if not math.isfinite(energy) or f.shape != external.shape or not np.isfinite(f).all():
            raise ValueError("Invalid force evaluation")
        return energy - float(np.sum(external * (y - start))), f + external

    return at


def refine(force, frame, metric, y, *, target, limit=512):
    """Local preconditioned nonlinear conjugate gradient after coarse L-BFGS.

    Curvatures come from differences of gradients. Reject a move out of the
    local basin or uphill beyond the roundoff allowance. Convergence is tested
    on the norm of all unrestrained Cartesian forces.
    """
    if not math.isfinite(target) or not 1e-9 <= target <= 1e-4 or not 0 <= limit <= 768:
        raise ValueError("Invalid force goal or iteration bound")
    mobile = ~frame.hub
    anchor = y
    energy, f = force(y)
    residual = norm(f[mobile])
    g = metric.pull(-f[mobile].ravel())
    d = -g
    reason = "iteration limit"
    steps = 0
    calls = 1
    while residual > target and steps < limit:
        slope = float(d @ g)
        if steps % 72 == 0 or slope >= 0:
            d = -g
            slope = -float(g @ g)
        v = metric.step(d).reshape(-1, 3)
        size = float(np.max(np.abs(v)))
        if not math.isfinite(size) or size <= 0:
            reason = "bad direction"
            break
        delta = 1e-6 / size
        probe = y.copy()
        probe[mobile] += delta * v
        _, f1 = force(probe)
        calls += 1
        curvature = float(np.sum((f[mobile] - f1[mobile]) * v) / delta)
        if not math.isfinite(curvature) or curvature <= 0:
            reason = "bad local curvature"
            break
        move = y.copy()
        move[mobile] += (-slope / curvature) * v
        if departure(move, anchor) > 0.005:
            reason = "outside local region"
            break
        e2, f2 = force(move)
        calls += 1
        if e2 > energy + 2e-7:
            reason = "uphill"
            break
        h = metric.pull(-f2[mobile].ravel())
        d = -h + max(0.0, float(h @ (h - g) / (g @ g))) * d
        y, g, energy, f = move, h, e2, f2
        residual = norm(f[mobile])
        steps += 1
    if not np.array_equal(y[frame.hub], frame.x[frame.hub]):
        raise ValueError("Moved the hub")
    return (
        y,
        f,
        dict(
            evaluations=calls,
            steps=steps,
            finish="tolerance" if residual <= target else reason,
            residual_eV_A=residual,
        ),
    )


def relax(compute, frame, metric, start, nominal, *, target=1e-6):
    """Minimize internal energy minus external work and return the internal forces."""
    if start.shape != frame.x.shape or not np.array_equal(start[frame.hub], frame.x[frame.hub]):
        raise ValueError("Expected a fixed hub")
    load = frame.external(nominal)
    force = applied(compute, start, load)
    coarse, y, _, _ = stationary.solve(force, start, frame.hub, metric, target=0.0004)
    pos, total, info = refine(force, frame, metric, y, target=target)
    energy, f = compute(pos)
    if not np.allclose(f + load, total, rtol=0, atol=2e-7):
        raise ValueError("Inconsistent forces")
    return pos, energy, f, dict(coarse=coarse, refine=info)


def diagnostics(frame, base, y, energy, f, nominal):
    if (
        base.shape != frame.x.shape
        or y.shape != frame.x.shape
        or f.shape != frame.x.shape
        or not math.isfinite(energy)
        or not all(np.isfinite(q).all() for q in (base, y, f))
        or not np.array_equal(y[frame.hub], frame.x[frame.hub])
    ):
        raise ValueError("Invalid evaluated state")
    hub = frame.hub
    external = frame.external(nominal)
    supports = np.where(hub[:, None], -f, external)
    applied_moment = np.cross(y, external).sum(axis=0)
    return dict(
        nominal_pN_nm=nominal,
        axial_pN_nm=float(applied_moment[2] * EV_TO_PN_NM),
        external_force_pN=(external.sum(axis=0) * (10 * EV_TO_PN_NM)).tolist(),
        energy_eV=energy,
        shift=frame.shift(y, base),
        max_departure_A=departure(y, base),
        max_relaxation_A=departure(y, frame.x),
        free_norm_eV_A=norm((f + external)[~hub]),
        internal_net_eV_A=norm(f.sum(axis=0)),
        internal_moment_eV=norm(np.cross(y, f).sum(axis=0)),
        balance_eV_A=norm(supports.sum(axis=0)),
        moment_error_pN_nm=norm(np.cross(y, supports).sum(axis=0)) * EV_TO_PN_NM,
    )
