"""Torque steps on a heated free rim. Use Å, ps, eV, radians and a constant mass matrix."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.gears.flexible import KB
from nanollm.mechanics import EV_TO_PN_NM


class Instability(ValueError):
    """A nonphysical step. Keep this start in the attempted count."""


def count(duration_fs, step_fs):
    if not (math.isfinite(duration_fs) and math.isfinite(step_fs) and 0 < step_fs <= duration_fs):
        raise ValueError("Bad time span")
    steps = round(duration_fs / step_fs)
    if steps * step_fs != duration_fs:
        raise ValueError("Time window is not an integer number of steps")
    return steps


def checksum(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


class Fixture:
    """Use the original drawing for site membership, its relaxed pose for angle zero."""

    def __init__(self, numbers, drawing, reference):
        numbers, drawing = np.asarray(numbers), np.asarray(drawing)
        self.x0 = np.array(reference, dtype=float, order="C", copy=True)
        if (
            numbers.ndim != 1
            or numbers.dtype.kind not in "iu"
            or not np.isin(numbers, (1, 6)).all()
            or self.x0.shape != (len(numbers), 3)
            or self.x0.shape != drawing.shape
            or not np.isfinite(self.x0).all()
            or not np.isfinite(drawing).all()
        ):
            raise ValueError("Invalid gear")
        r = np.hypot(drawing[:, 0], drawing[:, 1])
        self.hub = np.flatnonzero(r <= 10)
        self.rim = np.flatnonzero(r >= 40)
        self.free = np.flatnonzero((r > 10) & (r < 40))
        if not all(len(u) for u in (self.hub, self.rim, self.free)):
            raise ValueError("Empty constraint or interior")
        if not np.array_equal(self.x0[self.hub], drawing[self.hub]):
            raise ValueError("Displaced hub")
        a, b = drawing[self.rim], self.x0[self.rim]
        angle = math.atan2(
            np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, :2] * b[:, :2])
        )
        c, s = math.cos(angle), math.sin(angle)
        test = np.column_stack((c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1], a[:, 2]))
        if not np.allclose(test, b, atol=2e-10, rtol=0):
            raise ValueError("Distorted rim")
        self.rxy = b[:, :2].copy()
        masses = np.where(numbers == 6, 12.011, 1.008) * INERTIA_CONVERSION
        self.atomic = masses
        self.inertia = float(np.sum(masses[self.rim] * np.sum(self.rxy**2, axis=1)))
        self.mass = np.r_[np.repeat(masses[self.free], 3), self.inertia]
        self.q0 = np.r_[self.x0[self.free].ravel(), 0.0]

    def place(self, q):
        if q.shape != self.mass.shape or not np.isfinite(q).all():
            raise Instability("coordinates")
        out = self.x0.copy()
        out[self.free] = q[:-1].reshape(-1, 3)
        c, s = math.cos(q[-1]), math.sin(q[-1])
        x, y = self.rxy.T
        out[self.rim, 0] = c * x - s * y
        out[self.rim, 1] = s * x + c * y
        if np.max(np.abs(out - self.x0)) > 5.5:
            raise Instability("displacement")
        return out

    def velocity(self, x, v):
        out = np.zeros_like(x)
        out[self.free] = v[:-1].reshape(-1, 3)
        out[self.rim, 0] = -v[-1] * x[self.rim, 1]
        out[self.rim, 1] = v[-1] * x[self.rim, 0]
        return out

    def project(self, x, f):
        """Generalized internal force. Hub held, free atoms independent, rim rotates."""
        a, b = x[self.rim], f[self.rim]
        torque = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        return np.r_[f[self.free].ravel(), torque]

    def kinetic(self, v):
        return float(0.5 * np.sum(self.mass * v**2))


def normal_pair(first, second, half_decay):
    """One coarse OU innovation from the very same two fine innovations."""
    if not 0 < half_decay <= 1 or first.shape != second.shape:
        raise ValueError("Bad OU pair")
    return (half_decay * first + second) / math.sqrt(1 + half_decay**2)


class Heat:
    def __init__(self, fixture, seed, stream, temperature, friction, dt_ps, *, coarse):
        if (
            type(seed) is not int
            or seed <= 0
            or type(stream) is not int
            or stream < 0
            or type(coarse) is not bool
            or not 0 < temperature <= 500
            or not 0 < friction <= 50
            or not 0 < dt_ps <= 0.00025
        ):
            raise ValueError("Invalid heat bath")
        self.rng = np.random.Generator(np.random.PCG64([seed, stream]))
        self.scale = np.sqrt(KB * temperature / fixture.mass)
        self.initial = self.scale * self.rng.standard_normal(self.scale.shape)
        self.coarse = coarse
        self.dt = dt_ps
        self.decay = math.exp(-friction * dt_ps)
        self.half_decay = math.exp(-friction * dt_ps / 2)
        self.noise = self.scale * math.sqrt(-math.expm1(-2 * friction * dt_ps))

    def apply(self, v):
        if v.shape != self.scale.shape:
            raise ValueError("Changed bath size")
        z = self.rng.standard_normal(v.shape)
        if self.coarse:
            z = normal_pair(z, self.rng.standard_normal(v.shape), self.half_decay)
        return self.decay * v + self.noise * z


@dataclass
class State:
    q: np.ndarray
    v: np.ndarray
    x: np.ndarray
    f: np.ndarray
    u: float
    internal: np.ndarray

    @property
    def key(self):
        return checksum(self.q, self.v)

    def packed(self, fixture):
        v = fixture.velocity(self.x, self.v)
        return np.column_stack((self.x, v, self.f)).astype("<f8", copy=False).tobytes()


def measure(fixture, q, v, compute):
    if v.shape != fixture.mass.shape or not np.isfinite(v).all():
        raise Instability("velocity")
    x = fixture.place(q)
    u, f = compute(x)
    if f.shape != x.shape:
        raise ValueError("Wrong force shape")
    if not math.isfinite(u) or not np.isfinite(f).all():
        raise Instability("forces")
    return State(q, v, x, f, float(u), fixture.project(x, f))


class Motion:
    """A fresh integrator for each branch. Work and heat start at zero."""

    def __init__(self, fixture, compute, q, v, step_fs, load_pN_nm=0, *, bath=None):
        if (
            not 0 < step_fs <= 0.25
            or not math.isfinite(load_pN_nm)
            or (bath is not None and (load_pN_nm != 0 or bath.dt != step_fs * 0.001))
        ):
            raise ValueError("Invalid drive or bath")
        self.fixture = fixture
        self.compute = compute
        self.dt = step_fs * 0.001
        self.kick = 0.5 * self.dt / fixture.mass
        self.load = load_pN_nm / EV_TO_PN_NM
        self.bath = bath
        self.heat = 0.0
        self.state = measure(fixture, q.copy(), v.copy(), compute)
        self.q_ref = self.state.q.copy()
        self.initial = self.state.u + fixture.kinetic(self.state.v)
        self.peak = 0.0
        self.steps = 0

    def half(self, state):
        v = state.v + self.kick * state.internal
        v[-1] += self.kick[-1] * self.load
        return v

    def totals(self):
        state = self.state
        k = self.fixture.kinetic(state.v)
        work = float(self.load * (state.q[-1] - self.q_ref[-1]))
        residual = (state.u + k - self.initial) - work - self.heat
        if not math.isfinite(residual):
            raise Instability("energy")
        return k, work, residual

    def advance(self):
        s = self.state
        v = self.half(s)
        heat = 0.0
        if self.bath is None:
            q = s.q + self.dt * v
        else:
            q = s.q + 0.5 * self.dt * v
            start = self.fixture.kinetic(v)
            v = self.bath.apply(v)
            heat = self.fixture.kinetic(v) - start
            q = q + 0.5 * self.dt * v
        new = measure(self.fixture, q, v, self.compute)
        new.v = self.half(new)
        if not np.isfinite(new.v).all():
            raise Instability("velocity")
        self.state = new
        self.heat += heat
        self.steps += 1
        self.peak = max(self.peak, abs(self.totals()[2]))

    def sample(self):
        s = self.state
        k, w, r = self.totals()
        values = [
            float(s.q[-1]),
            float(s.v[-1]),
            s.u,
            k,
            float(s.internal[-1]),
            self.heat,
            w,
            r,
            self.peak,
            float(np.max(np.linalg.norm(s.x - self.fixture.x0, axis=1))),
        ]
        if not all(map(math.isfinite, values)):
            raise Instability("sample")
        return values
