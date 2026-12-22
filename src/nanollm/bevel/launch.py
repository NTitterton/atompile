"""Two freely rotating shaft ends on an otherwise flexible right-angle transmission.

Both external torques act on their respective end groups alone. An angular
coordinate for each end enforces the constraint. Velocities in the stored
state include the corresponding Cartesian velocities of those atoms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nanollm.gears.flexible import KB, kinetic, viscous

from . import dynamics as d
from . import elastic, geometry, motor

COLUMNS = (
    "time_ps",
    "drive_rad",
    "output_rad",
    "drive_rad_ps",
    "output_rad_ps",
    "potential_ev",
    "kinetic_ev",
    "input_ev",
    "positive_ev",
    "bath_ev",
    "load_ev",
    "residual_ev",
    "command_ev",
    "drive_torque_ev",
    "output_torque_ev",
    "mesh_nn",
    "imbalance_nn",
    "drive_rim_rad",
    "output_rim_rad",
    "drive_rim_rad_ps",
    "output_rim_rad_ps",
)


def count(time, dt):
    if not 0 < time < math.inf or not 0 < dt < math.inf:
        raise ValueError("Invalid integration time")
    n = round(time / dt)
    if n < 1 or abs(n * dt - time) > 1e-12:
        raise ValueError("Use a whole number of time steps")
    return n


@dataclass
class State:
    step: int
    x: np.ndarray
    v: np.ndarray
    f: np.ndarray
    potential: float
    angle: np.ndarray
    rate: np.ndarray
    initial: float
    command: float = 0.0
    net: float = 0.0
    positive: float = 0.0
    load: float = 0.0
    bath: float = 0.0


def tangent(axis, x):
    """The derivative of positions with respect to a right-handed rotation."""
    return np.cross(axis, x)


class End:
    """A single degree of freedom. The center need not be the center of mass."""

    def __init__(self, part, offset, positions, mass, fixed):
        self.axis = part.axis.copy()
        self.center = part.center + offset
        self.gear = part.gear_ids
        self.ids = self.gear[fixed[self.gear]]
        if len(self.ids) != 435:
            raise ValueError("Unexpected shaft end")
        self.start = positions[self.ids].copy()
        r = self.start - self.center
        self.cross = tangent(self.axis, r)
        self.flat = np.cross(self.cross, self.axis)
        self.inertia = 2 * kinetic(mass[self.ids], self.cross)
        if not self.inertia > 0:
            raise ValueError("A shaft end needs positive inertia")
        radius = np.linalg.norm(part.gear[:, 3:6], axis=1)
        self.rim = self.gear[radius >= np.quantile(radius, 0.90)]
        if fixed[self.rim].any():
            raise ValueError("The tooth samples must move freely")
        self.weights = mass[self.rim, None]
        self.start_rim = positions[self.rim] - self.center
        self.start_flat = self.start_rim - np.outer(self.start_rim @ self.axis, self.axis)
        self.start_cross = tangent(self.axis, self.start_rim)

    def pose(self, angle):
        # Written as a displacement so angle zero recovers every bit of the input.
        c, s = math.cos(angle), math.sin(angle)
        return self.start + (c - 1) * self.flat + s * self.cross, c * self.cross - s * self.flat

    def torque(self, x, f):
        g = tangent(self.axis, x[self.ids] - self.center)
        return float((g * f[self.ids]).sum())

    def observe(self, x, v):
        """Rim orientation from the relaxed start, and instantaneous angular rate."""
        p = x[self.rim] - self.center
        g = tangent(self.axis, p)
        angle = math.atan2(
            float((self.weights * self.start_cross * p).sum()),
            float((self.weights * self.start_flat * p).sum()),
        )
        moment = (self.weights * g * v[self.rim]).sum()
        inertia = (self.weights * g * g).sum()
        return angle, float(moment / inertia)


class System:
    def __init__(self, origin, design, trial, drive, dt):
        elastic.check_xyz(origin)
        if (
            not isinstance(design, d.Design)
            or not isinstance(drive, motor.Motor)
            or not isinstance(trial, d.Run)
            or trial.cold
            or drive.inertia != 1
            or not 1e-5 <= dt <= 2.5e-4
        ):
            raise ValueError("Expected a warm finite-motor launch at native inertia")
        self.dt = dt
        self.stride = count(drive.interval_ps, dt)
        self.drive = drive
        self.trial = trial
        self.drag = abs(trial.load / (d.TORQUE * trial.omega))
        self.origin = origin.copy()
        self.fixed = elastic.restraints("anchors")
        b = geometry.assembly()
        self.mass = geometry.mass(b.numbers) * d.INERTIA_CONVERSION
        self.anchors = self.fixed & (b.chunks < 2)
        self.output = (b.chunks == 0) | (b.chunks == 3)
        self.ends = tuple(
            End(p, off, self.origin, self.mass, self.fixed)
            for p, off in zip((b.drive, b.output), b.offsets(design.mount), strict=True)
        )
        self.inertia = np.array([end.inertia for end in self.ends])
        self.kick = (0.5 * dt / self.mass)[:, None]
        self.kick[self.fixed] = 0.0

    def start(self, x, v, e, f, *, spinning):
        for a in (x, v, f):
            elastic.check_xyz(a)
        if (
            not np.array_equal(x[self.fixed], self.origin[self.fixed])
            or v[self.fixed].any()
            or not math.isfinite(e)
        ):
            raise ValueError("Starts require stationary shaft ends and fixed tube anchors")
        v = v.copy()
        if spinning:
            for end in self.ends:
                v[end.gear] += self.trial.omega * tangent(end.axis, x[end.gear] - end.center)
        w = self.trial.omega if spinning else 0.0
        s = State(
            0,
            x.copy(),
            v,
            f.copy(),
            float(e),
            np.zeros(2),
            np.full(2, w),
            float(e) + kinetic(self.mass, v),
        )
        if spinning:
            s.command = float(self.drive.command(self.trial, 0.0, w))
        return s

    def torques(self, s):
        return np.array([end.torque(s.x, s.f) for end in self.ends])

    def advance(self, s, compute):
        """Kick, drift and kick. Hold one torque throughout the whole time step."""
        dt = self.dt
        applied = s.command
        tau = self.torques(s)
        tau[0] += applied
        mid = s.rate + 0.5 * dt * tau / self.inertia
        da = dt * mid[0]
        mid[1], absorbed, db = viscous(mid[1], self.drag, self.inertia[1], dt)
        s.net += applied * da
        s.positive += max(0.0, applied * da)
        s.load += absorbed
        s.angle += (da, db)
        # Only unconstrained sites drift in Cartesian coordinates.
        s.v += self.kick * s.f
        s.x += dt * s.v
        slopes = []
        for end, angle in zip(self.ends, s.angle, strict=True):
            s.x[end.ids], slope = end.pose(angle)
            slopes.append(slope)
        s.potential, s.f = compute(s.x)
        s.v += self.kick * s.f
        tau = self.torques(s)
        tau[0] += applied
        s.rate = mid + 0.5 * dt * tau / self.inertia
        for end, w, slope in zip(self.ends, s.rate, slopes, strict=True):
            s.v[end.ids] = w * slope
        s.step += 1
        if s.step % self.stride == 0:
            s.command = float(self.drive.command(self.trial, dt * s.step, s.rate[0]))

    def check(self, s, *, spinning):
        for a in (s.x, s.v, s.f):
            elastic.check_xyz(a)
        for end, angle, w in zip(self.ends, s.angle, s.rate, strict=True):
            x, slope = end.pose(angle)
            if not np.array_equal(s.x[end.ids], x) or not np.allclose(
                s.v[end.ids], slope * w, rtol=0, atol=2e-13
            ):
                raise ValueError("Shaft constraint violated")
        if (
            not np.array_equal(s.x[self.anchors], self.origin[self.anchors])
            or s.v[self.anchors].any()
        ):
            raise ValueError("Tube moved at its fixed sites")
        if not spinning and (
            s.angle.any() or s.rate.any() or s.net or s.load or s.positive or s.command
        ):
            raise ValueError("Motion during preparation")
        if spinning and s.bath:
            raise ValueError("Bath active during drive")
        if not np.isfinite(self.row(s)).all():
            raise ValueError("Nonfinite energy or angular state")

    def row(self, s):
        k = kinetic(self.mass, s.v)
        residual = s.net + s.bath - s.load - (s.potential + k - s.initial)
        net = s.f[self.output].sum(0)
        (a, u), (b, v) = (end.observe(s.x, s.v) for end in self.ends)
        return (
            s.step * self.dt,
            *s.angle,
            *s.rate,
            s.potential,
            k,
            s.net,
            s.positive,
            s.bath,
            s.load,
            residual,
            s.command,
            *self.torques(s),
            d.NN * float(np.linalg.norm(net)),
            d.NN * float(np.linalg.norm(s.f.sum(0))),
            a,
            b,
            u,
            v,
        )


class Bath:
    """Langevin preparation with prescribed stationary ends. One generator per block."""

    def __init__(self, system, seed, block, kelvin, friction):
        if (
            type(seed) is not int
            or seed < 1
            or type(block) is not int
            or block < 1
            or not 0 < kelvin <= 500
            or not 0 < friction <= 50
        ):
            raise ValueError("Invalid heat settings")
        self.system = system
        self.decay = math.exp(-system.dt * friction)
        sigma = np.sqrt(KB * kelvin / system.mass * (1 - self.decay**2))
        sigma[system.fixed] = 0
        self.sigma = sigma[:, None]
        self.rng = np.random.default_rng([seed, block])

    def advance(self, s, compute):
        if s.rate.any() or s.angle.any() or s.command:
            raise ValueError("Moving supports during heating")
        q = self.system
        s.v += q.kick * s.f
        s.x += q.dt * 0.5 * s.v
        before = kinetic(q.mass, s.v)
        s.v *= self.decay
        s.v += self.sigma * self.rng.standard_normal(s.v.shape)
        s.bath += kinetic(q.mass, s.v) - before
        s.x += q.dt * 0.5 * s.v
        s.potential, s.f = compute(s.x)
        s.v += q.kick * s.f
        s.step += 1
