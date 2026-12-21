"""Prescribed drive, free output and a viscous load on the bevel assembly."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN as NN
from nanollm.mechanics import EV_TO_PN_NM as TORQUE

from . import contact
from .geometry import PITCH, Mount, assembly, mass

NODES = 4096


def measured(piece, n=NODES):
    if type(n) is not int or not 512 <= n <= 65536:
        raise ValueError("Use 512 to 65536 angles")
    theta = np.arange(n) * (2 * np.pi / n)
    return contact.scan(piece.tube, piece.gear, np.column_stack([theta * 0, theta]))


def sampling(table, theta):
    table = contact.packed(table, 8)
    t = np.require(theta, dtype=np.float64, requirements=["C", "A"])
    if t.ndim != 1 or not 0 < len(t) <= 1_000_000:
        raise ValueError("Expected between one and one million angles")
    result = np.empty((len(t), 8))
    if contact.library().bevel_support(len(table), table, len(t), t, result):
        raise ValueError("Invalid frozen support or angles")
    return result


def lower_ratio(piece, table):
    """A half-sample rotation displaces any site by at most radius times pi/n."""
    return float(table[:, 7].min() - np.pi * piece.radius / (len(table) * 2.65))


@dataclass(frozen=True)
class Support:
    drive: np.ndarray
    output: np.ndarray

    def __post_init__(self):
        n = len(self.drive)
        if not 512 <= n <= 65536 or len(self.output) != n:
            raise ValueError("Use matching angular grids")
        for key in ("drive", "output"):
            table = contact.packed(getattr(self, key), 8)
            if not (table[:, 4] == 0).all() or not (table[:, 7] > 0).all():
                raise ValueError("Expected stationary tubes and positive clearances")
            table.flags.writeable = False
            object.__setattr__(self, key, table)

    def bound(self):
        body = assembly()
        return min(lower_ratio(body.drive, self.drive), lower_ratio(body.output, self.output))


@dataclass(frozen=True)
class Design:
    mount: Mount = Mount()
    phase: float = 0.0
    input_tube: float = 0.0
    output_tube: float = 0.0

    def __post_init__(self):
        if not isinstance(self.mount, Mount):
            raise ValueError("Expected a shaft mounting")
        for v, limit in ((self.phase, 0.35), (self.input_tube, 1.0), (self.output_tube, 1.0)):
            if type(v) not in (float, int) or not np.isfinite(v) or abs(v) > limit:
                raise ValueError("Use phase in teeth and tube offsets in revolutions")

    def positions(self, alpha=0.0, beta=None):
        body = assembly()
        if beta is None:
            beta = alpha + self.phase * PITCH
        x = body.pose(self.mount, alpha, beta)
        for gear, offset, d in zip(
            (body.drive, body.output),
            (self.input_tube, self.output_tube),
            body.offsets(self.mount),
            strict=True,
        ):
            if offset:
                rotation = Rotation.from_rotvec(gear.axis * offset * (2 * np.pi))
                x[gear.tube_ids] = (
                    rotation.apply(body.xyz[gear.tube_ids] - gear.center) + gear.center + d
                )
        return x


@dataclass(frozen=True)
class Run:
    pitch_ps: float = 18.0
    load: float = 360.0
    cold: bool = False
    dt: float = 0.01
    pitches: int = 8
    start: float = 0.0

    def __post_init__(self):
        if (
            type(self.cold) is not bool
            or type(self.pitches) is not int
            or any(
                type(x) not in (int, float) or not np.isfinite(x)
                for x in (self.pitch_ps, self.load, self.dt, self.start)
            )
            or not 4 <= self.pitch_ps <= 120
            or not 1 <= abs(self.load) <= 20000
            or not 0.0005 <= self.dt <= 0.025
            or not 1 <= self.pitches <= 32
            or abs(self.start) > 8
            or self.steps > 1_000_000
        ):
            raise ValueError("Invalid bevel trial")

    @property
    def steps(self):
        return int(np.ceil(self.end / self.dt))

    @property
    def end(self):
        return (self.pitches + 0.5 * self.cold) * self.pitch_ps

    @property
    def omega(self):
        return float(np.copysign(PITCH / self.pitch_ps, self.load))


class Motion(NamedTuple):
    design: Design
    trial: Run
    trace: np.ndarray
    housing_bound: float


def solve(design, trial, support):
    s = assembly()
    a, b = map(lambda x: contact.packed(x, 10), s.meshing(design.mount))
    ramp = trial.pitch_ps * trial.cold
    args = np.array(
        [
            trial.end / trial.steps,
            trial.omega,
            ramp,
            s.output.inertia,
            abs(trial.load / (TORQUE * trial.omega)),
            (trial.start + design.phase) * PITCH,
            design.input_tube * (2 * np.pi),
            design.output_tube * (2 * np.pi),
            trial.start * PITCH,
        ],
        np.float64,
    )
    out = np.empty((trial.steps + 1, 24), np.float64)
    n = contact.library().bevel_drive(
        len(a),
        a,
        len(b),
        b,
        len(support.drive),
        support.drive,
        support.output,
        trial.steps,
        args,
        out,
    )
    if not 1 <= n <= len(out) or not np.isfinite(out[:n]).all():
        raise ValueError("Failed bevel integration")
    return Motion(design, trial, out[:n].copy() if n < len(out) else out, support.bound())


def required_force(piece, angle, speed, acceleration):
    """Mass times center-of-mass acceleration in eV/Å."""
    w = mass(assembly().numbers[piece.gear_ids]) * INERTIA_CONVERSION
    cos = w @ piece.gear[:, 3:6]
    sin = w @ piece.gear[:, 6:9]
    c = np.cos(angle)
    s = np.sin(angle)
    return np.outer(-c * speed**2 - s * acceleration, cos) + np.outer(
        -s * speed**2 + c * acceleration, sin
    )


def loads(sim):
    """Compute the mesh, two shaft and two constraint forces in the lab frame."""
    d, trial, t, _ = sim
    body = assembly()
    speed = trial.omega
    if trial.cold:
        w = speed * np.minimum(1.0, t[:, 0] / trial.pitch_ps)
        acc = np.where(t[:, 0] < trial.pitch_ps, speed / trial.pitch_ps, 0.0)
    else:
        w, acc = speed, 0.0
    v = t[:, 3]
    drag = abs(trial.load / (TORQUE * speed))
    ca = required_force(body.drive, t[:, 1], w, acc)
    cb = required_force(body.output, t[:, 2], v, (t[:, 7] - v * drag) / body.output.inertia)
    f = t[:, 9:12]
    a = Rotation.from_rotvec(body.drive.axis * d.input_tube * (2 * np.pi)).apply(t[:, 12:15])
    b = Rotation.from_rotvec(body.output.axis * d.output_tube * (2 * np.pi)).apply(t[:, 15:18])
    return dict(mesh=f, shaft_a=a, shaft_b=b, guide_a=ca + f - a, guide_b=cb - f - b)


def summarize(sim):
    d, trial, t, bound = sim
    time, alpha, beta, v, work, energy, ta = t[:, :7].T
    err = (beta - alpha) / PITCH
    s = assembly()
    w = trial.omega * (np.minimum(1, time / trial.pitch_ps) if trial.cold else np.ones_like(time))
    dk = 0.5 * s.drive.inertia * np.diff(w * w)
    delta = np.diff(alpha)
    ramp_torque = dk / delta
    first = ramp_torque - ta[:-1]
    last = ramp_torque - ta[1:]
    net = float(0.5 * np.dot(delta, first + last))
    positive = float(0.5 * (np.maximum(delta * first, 0) + np.maximum(delta * last, 0)).sum())
    peak = float(max(np.max(abs(first), initial=0), np.max(abs(last), initial=0), abs(ta[0])))
    change = float(
        energy[-1] - energy[0] + dk.sum() + 0.5 * s.output.inertia * (v[-1] ** 2 - v[0] ** 2)
    )
    residual = net - work[-1] - change
    supply = positive + max(0.0, -change)
    ratio = (beta[-1] - beta[0]) / (alpha[-1] - alpha[0]) if len(t) > 1 else 0.0
    forces = {k: float(np.linalg.norm(a, axis=1).max() * NN) for k, a in loads(sim).items()}
    if t[-1, 8] < 0.62:
        status = "collision"
    elif abs(err[-1]) > 0.45:
        status = "slipped"
    elif len(t) != trial.steps + 1:
        raise ValueError("Incomplete trajectory")
    else:
        status = "completed"
    return dict(
        design=asdict(d),
        trial=asdict(trial),
        status=status,
        steps=len(t) - 1,
        dt_ps=trial.end / trial.steps,
        elapsed_ps=float(time[-1]),
        ratio=float(ratio),
        phase_teeth=float(abs(err).max()),
        r_over_sigma=float(t[:, 8].min()),
        bearing_ratio_bound=bound,
        peak_nn=forces,
        peak_input_pn_nm=peak * TORQUE,
        motor_positive_ev=positive,
        net_ev=net,
        load_ev=float(work[-1]),
        change_ev=change,
        residual_ev=float(residual),
        relative_error=float(abs(residual) / max(positive, abs(change), work[-1], 1.0e-8)),
        delivery=float(work[-1] / supply if supply > 0 else 0.0),
    )
