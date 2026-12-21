"""Mobile-atom transmission segment with one prescribed input and one loaded end ring.

The consecutive drive positions are exact. The follower ring has one angular degree
of freedom. All other atomic coordinates are integrated directly using LAMMPS forces.
The viscous part of the angular dynamics is integrated analytically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from .dynamics import INERTIA_CONVERSION
from .parts import rotate

KB = 1.380649e-23 / 1.602176634e-19
COLUMNS = (
    "time_ps",
    "input_rad",
    "output_rad",
    "output_rad_ps",
    "potential_ev",
    "kinetic_ev",
    "input_work_ev",
    "positive_work_ev",
    "load_work_ev",
    "residual_ev",
    "reaction_nn",
    "input_torque_ev",
    "output_support_torque_ev",
    "output_support_force_nn",
    "temperature_k",
    "free_input_rad_ps",
    "free_output_rad_ps",
)
HEAT_COLUMNS = (
    "time_ps",
    "potential_ev",
    "kinetic_ev",
    "temperature_k",
    "bath_heat_ev",
    "residual_ev",
)


def tangent(radius):
    out = np.zeros_like(radius)
    out[:, 0] = -radius[:, 1]
    out[:, 1] = radius[:, 0]
    return out


def torque(x, f):
    return float(x[:, 0] @ f[:, 1] - x[:, 1] @ f[:, 0])


def kinetic(mass, speed):
    return max(0.0, 0.5 * float(np.einsum("i,ij,ij->", mass, speed, speed)))


def angular(mass, positions, speed):
    return torque(positions, mass[:, None] * speed) / (2 * kinetic(mass, tangent(positions)))


def viscous(w, drag, inertia, dt):
    """Return final speed, absorbed work and the two half-drifts around exact damping."""
    if dt <= 0 or drag < 0 or inertia <= 0 or not math.isfinite(w + drag + inertia + dt):
        raise ValueError("Invalid load")
    fraction = dt * drag / inertia
    after = w * math.exp(-fraction)
    work = -0.5 * inertia * w**2 * math.expm1(-2 * fraction)
    return after, work, 0.5 * dt * (w + after)


@dataclass
class State:
    step: int
    x: np.ndarray
    v: np.ndarray
    potential: float
    f: np.ndarray
    theta: float = 0.0
    omega: float = 0.0
    net: float = 0.0
    positive: float = 0.0
    load: float = 0.0
    initial: float = 0.0


class System:
    def __init__(self, frame, compute, dt):
        if not 0.00001 <= dt <= 0.00025 or not frame.load:
            raise ValueError("Step out of bounds or absent load")
        self.compute = compute
        self.dt = dt
        self.goal = frame.speed[0]
        self.split = frame.split
        self.m = frame.mass * INERTIA_CONVERSION
        self.xyz = frame.xyz
        self.axis = np.array([frame.pose[2], 0.0, 0.0])
        fixed = frame.fixed
        ids = np.arange(len(fixed))
        self.a = np.flatnonzero(fixed & (ids < frame.split))
        self.b = np.flatnonzero(fixed & (ids >= frame.split))
        self.mobile = np.flatnonzero(~fixed)
        self.groups = (
            self.mobile[self.mobile < frame.split],
            self.mobile[self.mobile >= frame.split],
        )
        if min(map(len, (*self.groups, self.a, self.b))) < 1 or not np.all(self.m > 0):
            raise ValueError("Missing anchors, free atoms or positive masses")
        self.kick = (0.5 * dt / self.m)[:, None]
        self.kick[fixed] = 0.0
        self.a0 = frame.xyz[self.a]
        self.b0 = frame.xyz[self.b] - self.axis
        self.inertia = 2 * kinetic(self.m[self.b], tangent(self.b0))
        self.drag = abs(frame.load / (EV_TO_PN_NM * self.goal * frame.pair.ratio))
        if self.inertia <= 0 or not self.drag > 0:
            raise ValueError("Invalid rotating support")
        self.clamps = fixed

    def initial(self, x, v, omega=None):
        if (
            x.shape != self.xyz.shape
            or x.shape != v.shape
            or not np.isfinite(x + v).all()
            or np.any(v[self.clamps])
            or not np.array_equal(x[self.clamps], self.xyz[self.clamps])
        ):
            raise ValueError("Invalid starting coordinates or velocities")
        potential, f = self.compute(x)
        s = State(0, x.copy(), v.copy(), potential, f.copy())
        if omega is not None:
            for idx, rate, ref in zip(
                self.groups, (self.goal, omega), (0.0, self.axis), strict=True
            ):
                s.v[idx] += rate * tangent(s.x[idx] - ref)
            s.omega = omega
        s.initial = s.potential + self.total_kinetic(s)
        return s

    def total_kinetic(self, s):
        # Both end-ring velocities are represented separately. The prescribed input
        # has a constant kinetic energy and cancels in the energy difference.
        return kinetic(self.m, s.v) + 0.5 * self.inertia * s.omega**2

    def temperature(self, s):
        free = kinetic(self.m, s.v)
        spins = []
        for idx, ref in zip(self.groups, (0.0, self.axis), strict=True):
            radius = s.x[idx] - ref
            w = angular(self.m[idx], radius, s.v[idx])
            spins.append(w)
            free -= w**2 * kinetic(self.m[idx], tangent(radius))
        return 2 * free / ((3 * len(self.mobile) - 2) * KB), *spins

    def input(self, s):
        return -torque(s.x[self.a], s.f[self.a])

    def output(self, s):
        return torque(s.x[self.b] - self.axis, s.f[self.b])

    def advance(self, s):
        old = self.input(s)
        s.v += self.kick * s.f
        omega = s.omega + self.output(s) * self.dt / (2 * self.inertia)
        omega, work, delta = viscous(omega, self.drag, self.inertia, self.dt)
        s.x += self.dt * s.v
        s.theta += delta
        s.step += 1
        da = self.goal * self.dt
        s.x[self.a] = rotate(self.a0, s.step * da)
        s.x[self.b] = rotate(self.b0, s.theta) + self.axis
        s.potential, s.f = self.compute(s.x)
        s.v += self.kick * s.f
        s.omega = omega + self.output(s) * self.dt / (2 * self.inertia)
        new = self.input(s)
        s.load += work
        s.net += da * (old + new) * 0.5
        s.positive += 0.5 * (max(da * old, 0.0) + max(da * new, 0.0))

    def observation(self, s):
        energy = self.total_kinetic(s)
        residual = s.net - s.load - (s.potential + energy - s.initial)
        net = s.f[self.split :].sum(0)
        support = s.f[self.b].sum(0)
        return (
            s.step * self.dt,
            s.step * self.dt * self.goal,
            s.theta,
            s.omega,
            s.potential,
            energy,
            s.net,
            s.positive,
            s.load,
            residual,
            float(np.linalg.norm(net)) * EV_PER_ANGSTROM_TO_NN,
            self.input(s),
            self.output(s),
            float(np.linalg.norm(support)) * EV_PER_ANGSTROM_TO_NN,
            *self.temperature(s),
        )

    def heat(self, s, decay, sigma, noise):
        if s.omega != 0 or s.theta != 0 or not 0 < decay < 1:
            raise ValueError("Thermostat is restricted to a stationary mounting")
        s.v += self.kick * s.f
        s.x += self.dt * 0.5 * s.v
        before = kinetic(self.m, s.v)
        s.v *= decay
        s.v += sigma * noise
        s.net += kinetic(self.m, s.v) - before
        s.x += self.dt * 0.5 * s.v
        s.step += 1
        s.potential, s.f = self.compute(s.x)
        s.v += self.kick * s.f

    def heat_observation(self, s):
        ke = kinetic(self.m, s.v)
        return (
            s.step * self.dt,
            s.potential,
            ke,
            2 * ke / (3 * len(self.mobile) * KB),
            s.net,
            s.net - (s.potential + ke - s.initial),
        )


class Thermal:
    """Common random variates for retained sites, independent new draws for caps."""

    def __init__(self, frame, system, kelvin, friction, seed):
        if not 0 < kelvin <= 500 or not 1 <= friction <= 50 or seed < 1:
            raise ValueError("Invalid thermal preparation")
        self.decay = math.exp(-system.dt * friction)
        self.scale = np.sqrt(KB * kelvin / system.m[:, None])
        self.scale[system.clamps] = 0.0
        self.sigma = self.scale * math.sqrt(1 - self.decay**2)
        self.rng = np.random.default_rng(seed)
        ids = frame.source.copy()
        # All retained original sites are addressed by their pre-cut source index.
        # A fixed stride keeps noise for these sites paired even after tooth edits.
        if not (ids.max() < 16384 and (ids < 0).sum() <= 4096):
            raise ValueError("Unexpected source mapping")
        ids[ids < 0] = 16384 + np.arange((ids < 0).sum())
        self.ids = ids

    def draw(self):
        return self.rng.standard_normal((20480, 3))[self.ids]
