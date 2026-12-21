"""A coupled 8–16–16 train with a shared, freely turning idler.

The driver angle is prescribed. Both the idler and load obey torque balance.
The output has a viscous brake. The only interaction beyond nearest meshes
could be the outer pair, which we require to be out of range at every angle.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize

from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.gears.parts import Mesh, Rotor, packing
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.synthesis.space import AXIAL, SPACING, Domain

LIBRARY = Path(__file__).with_name("_chain.so")
# Columns 1:4 are absolute angles. Each contact force is on the right member.
MEASURES = ("energy_ev", "fx_ev_a", "fy_ev_a", "fz_ev_a", "left_ev", "right_ev", "r_sigma")
COLUMNS = ("time_ps", "a_rad", "b_rad", "c_rad", "b_rad_ps", "c_rad_ps", "load_work_ev") + tuple(
    link + "_" + key for link in ("ab", "bc") for key in MEASURES
)
CENTERS = (80.75, 99.95)
CENTER = (0, 0, 0, 4, 3, 0, 4, 3, 0)


class Unseated(ValueError):
    """The local seating procedure found no stable loaded contact."""


@dataclass(frozen=True)
class Duty:
    load: float = 900.0
    pitch: float = 50.0
    support: float = 8.0
    start: int = 0
    cold: bool = False
    scale: float = 1.0
    dx1: float = 0.0
    dz1: float = 0.0
    dx2: float = 0.0
    dz2: float = 0.0

    def __post_init__(self):
        if (
            type(self.start) is not int
            or type(self.cold) is not bool
            or not 0 <= self.start < 16
            or any(
                type(x) not in (float, int) or not math.isfinite(x)
                for k, x in asdict(self).items()
                if k not in ("start", "cold")
            )
            or not 100 <= abs(self.load) <= 2000
            or not 10 <= self.pitch <= 65
            or not 0 < self.support <= 30
            or not 0.95 <= self.scale <= 1.05
            or max(abs(self.dx1), abs(self.dx2)) > 1
            or max(abs(self.dz1), abs(self.dz2)) > 2
        ):
            raise ValueError("Invalid transmission duty")


def menus(domain: Domain):
    link = domain.choices("S8-S16")
    return (domain.cuts,) * 3 + link[2:] * 2


@dataclass(frozen=True)
class Train:
    program: tuple[int, ...]
    rotors: tuple[Rotor, Rotor, Rotor]
    duty: Duty
    # Each axial offset is relative to the preceding rotor.
    mounts: tuple[float, float, float, float]
    angles: tuple[float, float, float]

    @property
    def periods(self):
        return tuple(r.period for r in self.rotors)

    @property
    def inertia(self):
        return tuple(r.inertia * INERTIA_CONVERSION for r in self.rotors[1:])

    @property
    def centers(self):
        d, h, e, k = self.mounts
        return ((0.0, 0.0, 0.0), (d, 0.0, h), (d + e, 0.0, h + k))

    def placed(self, angles):
        return tuple(
            r.placed(angle, origin)
            for r, angle, origin in zip(self.rotors, angles, self.centers, strict=True)
        )

    def contact(self, angles):
        """Direct summation, independent of both neighbor lists."""
        a, b, c = self.rotors
        d, h, e, k = self.mounts
        x, y, z = np.moveaxis(np.asarray(angles), -1, 0)

        def read(u, v, left_angle, right_angle, span, shift):
            pose = np.stack(np.broadcast_arrays(left_angle, right_angle, span, shift), axis=-1)
            return Mesh(u, v).contacts(pose, scale=self.duty.scale)[..., [0, 1, 2, 3, 4, 5, 7]]

        return read(a, b, x, y, d, h), read(b, c, y, z, e, k)

    def start_angles(self, phases):
        a, b, c = self.angles
        _, pb, pc = self.periods
        u, v = np.moveaxis(np.asarray(phases), -1, 0)
        return np.stack(np.broadcast_arrays(a, b + pb * u, c + pc * (v - u)), axis=-1)

    def objective(self, phases):
        """Potential with the constant starting brake torque applied to C."""
        _, pb, pc = self.periods
        target = 0.0 if self.duty.cold else self.duty.load / EV_TO_PN_NM
        angles = self.start_angles(phases)
        ab, bc = self.contact(angles)
        value = ab[..., 0] + bc[..., 0] + target * (angles[..., 2] - self.angles[2])
        tb = ab[..., 5] + bc[..., 4]
        tc = bc[..., 5] - target
        grad = np.stack((pc * tc - pb * tb, -pc * tc), axis=-1)
        return value, grad, np.minimum(ab[..., 6], bc[..., 6])

    def seat(self):
        """Find one constrained local basin and verify both unrestrained torques."""
        grid = np.linspace(-0.32, 0.32, 9)
        phases = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1)
        value, _, gap = self.objective(phases)
        regions, _ = ndimage.label((gap > 0.62) & (value < 40))
        connected = regions[4, 4]
        if not connected:
            raise Unseated("center collision")
        index = np.argmin(np.where(regions == connected, value, np.inf))
        start = phases.reshape(-1, 2)[index]
        result = optimize.minimize(
            lambda x: self.objective(x)[:2],
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=[(-0.35, 0.35)] * 2,
            options={"gtol": 1e-7, "ftol": 1e-15, "maxiter": 64},
        )
        solution = result.x
        h = 1e-5
        probe = np.vstack((solution, solution + h * np.eye(2), solution - h * np.eye(2)))
        _, grad, clearance = self.objective(probe)
        curvature = (grad[1:3] - grad[3:]) / (2 * h)
        if (
            np.abs(solution).max() >= 0.35 - h
            or not np.isfinite(grad).all()
            or clearance[0] < 0.62
            or np.max(np.abs(grad[0])) > 1e-4
            or np.linalg.eigvalsh((curvature + curvature.T) * 0.5).min() <= 0
        ):
            raise Unseated("no resolved stable equilibrium")
        return tuple(map(float, solution))


def build(domain, program=CENTER, duty=Duty()):
    if len(program) != 9 or any(
        type(x) not in (int, np.int32, np.int64) or x not in available
        for x, available in zip(program, menus(domain), strict=True)
    ):
        raise ValueError("Invalid transmission program")
    cmd = tuple(map(int, program))
    a, b, c, x, z, j, y, w, k = cmd
    rotors = (domain.parts["S8"][a].part, domain.parts["S16"][b].part, domain.parts["S16"][c].part)
    if tuple(r.teeth for r in rotors) != (8, 16, 16):
        raise ValueError("Unexpected gear library")
    mounts = (
        CENTERS[0] + SPACING[x] + duty.dx1,
        AXIAL[z] + duty.dz1,
        CENTERS[1] + SPACING[y] + duty.dx2,
        AXIAL[w] + duty.dz2,
    )
    if mounts[0] + mounts[2] - rotors[0].radius - rotors[2].radius <= 3 * 3.4 * duty.scale:
        raise ValueError("Outer gears may interact")
    pa, pb, pc = (r.period for r in rotors)
    # Consume exactly one common idler angle. At each link the sum of
    # normalized angles has the half-tooth offset used in Mesh.poses.
    alpha = duty.start * pa
    beta = math.pi + pb * (0.5 + j - duty.start)
    gamma = math.pi + pc * (0.5 + k - beta / pb)
    return Train(cmd, rotors, duty, mounts, (alpha, beta, gamma))


@lru_cache(maxsize=1)
def integrator():
    fn = ctypes.CDLL(str(LIBRARY)).chain
    arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, arr] * 3 + [arr, ctypes.c_int, arr]
    fn.restype = ctypes.c_int
    return fn


def integrate(train, pitches, dt, phases):
    if (
        type(pitches) is not int
        or not 1 <= pitches <= 160
        or not 0.001 <= dt <= 0.02
        or len(phases) != 2
        or not all(abs(u) <= 0.35 for u in phases)
    ):
        raise ValueError("Invalid motion parameters")
    duty = train.duty
    ramp = duty.pitch if duty.cold else 0.0
    duration = pitches * duty.pitch + 0.5 * ramp
    n = math.ceil(duration / dt)
    if n > 2_000_000:
        raise ValueError("Too many steps")
    dt = duration / n
    pa, _, pc = train.periods
    rate = math.copysign(pa / duty.pitch, duty.load)
    ib, ic = train.inertia
    damping = abs(duty.load / EV_TO_PN_NM) * duty.pitch / pc
    param = np.array(
        [
            [
                *train.mounts,
                duty.scale,
                *train.periods,
                *train.angles,
                *phases,
                ramp,
                rate,
                dt,
                ib,
                ic,
                math.exp(-dt * damping / ic),
            ]
        ],
        dtype=np.float64,
    )
    buf = np.empty((n + 1, len(COLUMNS)))
    inputs = [x for r in train.rotors for x in (len(r.atoms), packing(r.atoms))]
    count = integrator()(*inputs, param, n, buf)
    if not 1 <= count <= n + 1 or not np.isfinite(buf[:count]).all():
        raise ValueError("Invalid coupled trajectory")
    return buf[:count], n


def diagnostics(train, trace):
    a, b, c = train.angles
    pa, pb, pc = train.periods
    turns = (trace[:, 1:4] - (a, b, c)) / (pa, pb, pc)
    u = turns[:, 0] + turns[:, 1]
    v = turns[:, 1] + turns[:, 2]
    # The force on B is the vector sum of its interactions with A and C.
    f, g = trace[:, 8:11], trace[:, 15:18]
    force = np.stack([np.linalg.norm(x, axis=1) for x in (f, f - g, g)], axis=1)
    return np.stack((u, v, v - u), axis=1), force * EV_PER_ANGSTROM_TO_NN


def summarize(train, trace, n):
    phase, force = diagnostics(train, trace)
    peak = float(np.max(abs(phase)))
    minimum = float(trace[:, [13, 20]].min())
    slip = bool((np.abs(phase[:, :2]) > 0.45).any())
    status = "slipped" if slip else ("collision" if minimum < 0.62 else "completed")
    if status == "completed" and len(trace) != n + 1:
        raise ValueError("Truncated integration")
    ib, ic = train.inertia
    ends = trace[[0, -1]]
    energy = ends[:, 7] + ends[:, 14] + 0.5 * (ib * ends[:, 4] ** 2 + ic * ends[:, 5] ** 2)
    change = float(energy[1] - energy[0])
    work_rate = -trace[:, 11]
    turns = np.diff(trace[:, 1])
    net = float(np.sum(0.5 * turns * (work_rate[1:] + work_rate[:-1])))
    positive_rate = np.maximum(0.0, np.sign(train.duty.load) * work_rate)
    positive = float(np.sum(0.5 * np.abs(turns) * (positive_rate[1:] + positive_rate[:-1])))
    delivered = float(trace[-1, 6])
    residual = net - delivered - change
    relative = abs(residual) / max(positive, delivered, abs(change), 1e-8)
    supply = positive + max(0.0, -change)
    delivery = delivered / supply if supply > 1e-10 and status == "completed" else None
    accurate = (
        delivery is not None and relative <= 0.005 and 0 <= delivery <= 1.0 + 2 * relative + 1e-8
    )
    advance = (ends[1, 1:4] - ends[0, 1:4]) / train.periods
    ratios = (-advance[1:] * [1.0, -1.0] / advance[0]).tolist() if advance[0] else None
    reaction = float(force.max())
    feasible = bool(
        accurate
        and minimum >= 0.68
        and peak <= 0.30
        and reaction <= train.duty.support
        and ratios is not None
        and max(abs(r - 1) for r in ratios) <= 0.05
    )
    return dict(
        status=status,
        steps=len(trace) - 1,
        elapsed_ps=float(trace[-1, 0]),
        dt_ps=float(trace[1, 0]) if len(trace) > 1 else None,
        accurate=accurate,
        admissible=feasible,
        ratio_fractions=ratios,
        peak_phase_teeth=peak,
        phase_peaks=np.abs(phase).max(axis=0).tolist(),
        min_r_over_sigma=minimum,
        peak_reaction_nn=reaction,
        reaction_peaks_nn=force.max(axis=0).tolist(),
        motor_peak_pn_nm=float(abs(work_rate).max()) * EV_TO_PN_NM,
        positive_work_ev=positive,
        net_work_ev=net,
        load_work_ev=delivered,
        delta_energy_ev=change,
        energy_error_ev=residual,
        energy_error_fraction=relative,
        delivery_fraction=delivery,
        credit=min(1.0, delivery) if feasible else 0.0,
    )


def simulate(train, pitches=16, dt=0.005):
    try:
        phases = train.seat()
    except Unseated as exc:
        return dict(
            status="unseated",
            reason=str(exc),
            steps=0,
            accurate=False,
            admissible=False,
            credit=0.0,
        ), None
    trace, n = integrate(train, pitches, dt, phases)
    stats = summarize(train, trace, n)
    return {**stats, "seated_phases": phases}, trace
