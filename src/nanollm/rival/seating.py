"""Can an edited H16 carry the target torque when its teeth can move?"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from nanollm.gears import dynamics, parts, stationary
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import game

UNSEATED = (
    "No initial collision-free mesh",
    "Initial load is outside the engagement",
    "Unresolved initial load",
)
RADIANS = 0.0125


def twist(x, force):
    return float(np.sum(x[:, 0] * force[:, 1] - x[:, 1] * force[:, 0]))


@dataclass(frozen=True)
class Frame:
    atoms: tuple
    edges: np.ndarray
    fixed: np.ndarray
    center: np.ndarray
    period: float
    phase: float
    load: float
    rigid: list

    @property
    def split(self):
        return len(self.atoms[0])

    @property
    def x(self):
        return np.vstack([a.xyz for a in self.atoms])

    @property
    def numbers(self):
        return np.concatenate([a.numbers for a in self.atoms])

    def placed(self, x):
        return tuple(
            type(a)(a.numbers, s)
            for a, s in zip(self.atoms, (x[: self.split], x[self.split :]), strict=True)
        )


def prepare(build, install, sign, radius, *, phase=None):
    if sign not in (-1, 1) or install.diameter != 0 or not 6 <= radius <= 20:
        raise ValueError("Expected bare atoms, two shaft cores, and signed load")
    model, nominal = game.placement(build, install)
    case = install.trials()[int(sign < 0)]
    m = nominal.shift(case["span_delta"], case["axial_delta"])
    load = case["load_pn_nm"]
    if phase is None:
        phase = dynamics.initialize(model, m.span, m.axial, m.clock, load / EV_TO_PN_NM, 1.0)
    if not abs(phase) <= 0.35:
        raise ValueError("Out of pocket")
    raw = model.poses(0, m.clock + phase, m.span, m.axial)
    pair = model.place(raw)
    fixed = []
    for r in (model.driver, model.follower):
        mask = np.linalg.norm(r.atoms.xyz[:, :2], axis=1) <= radius
        if not mask.any() or mask.all():
            raise ValueError("Empty core or rim")
        fixed.append(mask)
    edges = np.vstack([model.driver.bonds, model.follower.bonds + len(pair[0])])
    return Frame(
        pair,
        edges,
        np.concatenate(fixed),
        np.array([m.span, 0, m.axial]),
        model.follower.period,
        phase,
        load,
        model.contacts(raw).tolist(),
    )


class Chart:
    """Fixed input core, one output rotation and independent local displacements."""

    def __init__(self, frame, transform=None):
        self.frame = frame
        self.mobile = ~frame.fixed
        self.follow = slice(frame.split, None)
        self.ref = frame.x
        self.map = transform or stationary.Transform(
            stationary.springs(self.ref, frame.edges, [], frame.fixed)
        )
        self.dim = 1 + int(self.mobile.sum()) * 3

    def point(self, v):
        phi = float(v[0]) * RADIANS
        xyz = self.ref.copy()
        xyz[self.mobile] += self.map.step(v[1:]).reshape(-1, 3)
        shift = self.frame.center
        xyz[self.follow] = parts.rotate(xyz[self.follow] - shift, phi) + shift
        return phi, xyz

    def pull(self, angle, x, f):
        """Derivative of E − external torque × follower angle in chart coordinates."""
        tau = twist(x[self.follow] - self.frame.center, f[self.follow])
        q = -f.copy()
        q[self.follow] = parts.rotate(q[self.follow], -angle)
        g = self.map.pull(q[self.mobile].ravel())
        return np.r_[-RADIANS * (tau + self.frame.load / EV_TO_PN_NM), g]


def bounds(frame, budget):
    if not 0 < budget <= 0.2:
        raise ValueError("Expected a local rotation bound")
    return (
        max(-budget, -0.35 - frame.phase) * frame.period,
        min(budget, 0.35 - frame.phase) * frame.period,
    )


def balance(frame, x, f):
    cut = frame.split
    axis = x[cut:] - frame.center
    output = f[cut:]
    core = frame.fixed[cut:]
    tau = twist(axis, output) * EV_TO_PN_NM
    tc = twist(axis[core], output[core]) * EV_TO_PN_NM
    return dict(
        resultant_nn=float(np.linalg.norm(output.sum(0))) * EV_PER_ANGSTROM_TO_NN,
        core_nn=float(np.linalg.norm(output[core].sum(0))) * EV_PER_ANGSTROM_TO_NN,
        input_pn_nm=twist(x[:cut], f[:cut]) * EV_TO_PN_NM,
        mesh_pn_nm=tau,
        core_pn_nm=tc,
        mesh_error_pn_nm=abs(tau + frame.load),
        core_error_pn_nm=abs(tc + frame.load),
        free_ev_a=float(np.linalg.norm(f[~frame.fixed])),
    )


def contacts(frame, x):
    z = frame.numbers
    n = len(z)
    tree = cKDTree(x)
    i, j = tree.query_pairs(2.0, output_type="ndarray").T
    h = (z == 1).astype(np.int8)
    keep = np.linalg.norm(x[i] - x[j], axis=1) < np.array([2.0, 1.8, 1.7])[h[i] + h[j]]
    pairs = i[keep] * n + j[keep]
    u, v = np.sort(frame.edges.astype(np.int64), axis=1).T
    old = u * n + v
    added = np.setdiff1d(pairs, old)
    a, b = added // n, added % n
    kinds = h[a] + h[b]
    r = np.linalg.norm(x[a] - x[b], axis=1)
    close = r < np.array([1.7, 1.3, 1.1])[kinds]
    return dict(
        missing=len(np.setdiff1d(old, pairs)),
        extra=np.bincount(kinds, minlength=3).tolist(),
        inner=int(close.sum()),
        cross=int(np.sum((a < frame.split) & (b >= frame.split))),
        nearest=float(cKDTree(x[: frame.split]).query(x[frame.split :])[0].min()),
    )


def optimize(frame, compute, *, budget=0.15, limit=1200, target=0.001, torque=2.0, notify=None):
    if not (1 <= limit <= 5000 and 1.0e-6 <= target <= 0.01 and 0 < torque <= 10):
        raise ValueError("Invalid optimization controls")
    chart = Chart(frame)
    lo, hi = bounds(frame, budget)
    load = frame.load / EV_TO_PN_NM
    trace = []
    first = best = current = None

    def fitness(z):
        nonlocal first, best, current
        alpha, point = chart.point(z)
        en, f = compute(point)
        grad = chart.pull(alpha, point, f)
        reading = balance(frame, point, f)
        free = reading["free_ev_a"]
        tilted = en - load * alpha
        if not math.isfinite(tilted + free) or not np.isfinite(grad).all():
            raise ValueError("Invalid potential or gradient")
        trace.append([en, alpha, tilted, free, reading["mesh_pn_nm"], reading["core_pn_nm"]])
        current = (tilted, point, f, alpha, reading, len(trace) - 1)
        if first is None:
            first = current
        if best is None or tilted < best[0]:
            best = current
        if notify and (len(trace) == 1 or len(trace) % 100 == 0):
            notify(len(trace), trace[-1])
        return tilted, grad

    def stop(z):
        reading = current[4]
        if (
            reading["free_ev_a"] <= target
            and max(reading["mesh_error_pn_nm"], reading["core_error_pn_nm"]) <= torque
        ):
            raise StopIteration

    result = minimize(
        fitness,
        np.zeros(chart.dim),
        method="L-BFGS-B",
        jac=True,
        callback=stop,
        bounds=[(lo / RADIANS, hi / RADIANS)] + [(None, None)] * (chart.dim - 1),
        options=dict(maxiter=limit, maxls=38, maxcor=16, ftol=2.0e-15, gtol=1.0e-8),
    )
    _, y, f, alpha, _, idx = best
    if result.nfev != len(trace) or not lo - 1.0e-12 <= alpha <= hi + 1.0e-12:
        raise ValueError("Inconsistent solve")
    return dict(criterion=str(result.message), iterations=int(result.nit), index=idx), dict(
        start=first[1], force=first[2], loaded=y, final_force=f, history=np.asarray(trace)
    )
