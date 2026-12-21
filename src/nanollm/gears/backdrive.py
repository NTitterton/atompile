"""Drive either shaft of one fixed S8–S16 geometry with equivalent reference work."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from nanollm.mechanics import EV_TO_PN_NM

from . import beam, parts, retrofit, tandem


@dataclass(frozen=True)
class Program:
    """The large rotor sits at (+span, 0, axial) when viewed from the small one."""

    small: int
    large: int
    span: float
    axial: float
    register: int
    stagger: float | None = None
    trim: float = 0.0
    upper_axial: float | None = None

    def __post_init__(self):
        if (
            type(self.register) is not int
            or not 0 <= self.register < 16
            or any(type(k) is not int or not 0 <= k <= 60 for k in (self.small, self.large))
            or not 72 <= self.span <= 90
            or not abs(self.axial) <= 8
            or self.upper_axial is not None
            and not abs(self.upper_axial) <= 8
            or self.stagger is not None
            and not 0 <= self.stagger <= 1
            or not abs(self.trim) <= 0.08
            or self.stagger is None
            and (self.trim != 0 or self.upper_axial is not None)
        ):
            raise ValueError("Illegal two-shaft program")

    def move(self, ds, dz):
        return replace(
            self,
            span=self.span + ds,
            axial=self.axial + dz,
            upper_axial=self.upper_axial + dz if self.upper_axial is not None else None,
        )


def bodies(program):
    if program.small not in retrofit.variants("S8") or program.large not in retrofit.variants(
        "S16"
    ):
        raise ValueError("Unavailable surface cut")
    return parts.Mesh(
        retrofit.variants("S8")[program.small].part,
        retrofit.variants("S16")[program.large].part,
    )


def oriented(base, program, start=0.0):
    """A fractional start changes which teeth engage while retaining the register."""
    if not math.isfinite(start) or (base.driver.teeth, base.follower.teeth) != (8, 16):
        raise ValueError("Expected a finite start on the S8–S16 gears")
    a, b = base.driver, base.follower
    small = beam.reorient(a, a.period * start)
    large = beam.reorient(b, b.period * (program.register - start))
    if program.stagger is not None:
        # In the second plane advance the large wheel by the stagger and retard
        # the small one by the same number of pitches. Trim changes the phase.
        dz = program.upper_axial if program.upper_axial is not None else program.axial
        first = np.r_[a.atoms.xyz[:, 2], b.atoms.xyz[:, 2] + program.axial]
        extra = np.r_[a.atoms.xyz[:, 2], b.atoms.xyz[:, 2] + dz]
        if 76 + extra.min() - first.max() <= 3 * 3.4 * 1.05:
            raise ValueError("Insufficient separation between tracks")
        small = tandem.double(small, -a.period * program.stagger, 76.0)
        large = tandem.double(
            large, b.period * (program.stagger + program.trim), 76.0 + dz - program.axial
        )
    return parts.Mesh(small, large)


def exchange(mesh):
    """Put the original follower on the left, rotating the whole system about z by π."""
    a, b = mesh.driver, mesh.follower
    # poses() supplies the half pitch on whichever side is free, so compensate
    # for the change of basis before solving the new equilibrium.
    return parts.Mesh(beam.reorient(b, 0.5 * b.period), beam.reorient(a, -0.5 * a.period))


def exchange_pose(mesh, pose):
    a, b, d, h = np.moveaxis(np.asarray(pose), -1, 0)
    return np.stack(
        (b - np.pi - mesh.follower.period * 0.5, a + np.pi + mesh.driver.period * 0.5, d, -h),
        axis=-1,
    )


def check_swap(mesh, poses, scale=1.0):
    """Check both torque signs and the two polar axes on exactly the same poses."""
    other = exchange(mesh)
    direct = mesh.contacts(poses, scale=scale)
    mirror = other.contacts(exchange_pose(mesh, poses), scale=scale)[..., [0, 1, 2, 3, 5, 4, 6, 7]]
    mirror[..., 3] *= -1
    if not np.allclose(direct, mirror, atol=2e-8, rtol=1e-9):
        raise ValueError("Contact changes under a rigid swap")
    return np.max(np.abs(direct - mirror).reshape(-1, 8), axis=0)


@dataclass(frozen=True)
class Trial:
    # load is the signed magnitude specified on the actual output, in pN nm.
    input: str
    load: float
    pitch: float
    support: float = 8.0
    start: float = 0.0
    ds: float = 0.0
    dz: float = 0.0
    scale: float = 1.0
    dt: float = 0.02
    pitches: int = 16
    cold: bool = False

    def __post_init__(self):
        if (
            self.input not in ("S8", "S16")
            or not 0 < abs(self.load) <= 4000
            or not 10 <= self.pitch <= 200
            or not 1 <= self.support <= 32
            or not abs(self.start) <= 128
            or not abs(self.ds) <= 2
            or not abs(self.dz) <= 2
            or not 0.95 <= self.scale <= 1.05
            or not 0.0025 <= self.dt <= 0.03
            or type(self.pitches) is not int
            or not 1 <= self.pitches <= 48
            or type(self.cold) is not bool
        ):
            raise ValueError("Out of range backdrive trial")

    @property
    def reference_work(self):
        n = 16 if self.input == "S8" else 8
        return abs(self.load) * math.tau * self.pitches / n / EV_TO_PN_NM

    def swap(self):
        if self.input == "S8":
            return replace(self, input="S16", load=-self.load / 2)
        return replace(self, input="S8", load=-self.load * 2)


def setup(program, trial):
    program = program.move(trial.ds, trial.dz)
    mesh = oriented(bodies(program), program, trial.start)
    if trial.input == "S16":
        return exchange(mesh), tandem.Mount(program.span, -program.axial, 0)
    return mesh, tandem.Mount(program.span, program.axial, 0)


def run(program, trial, *, record=False):
    mesh, mount = setup(program, trial)
    duty = SimpleNamespace(
        load=trial.load, pitch=trial.pitch, support=trial.support, goal="delivery"
    )
    result = tandem.evaluate(
        mesh,
        mount,
        duty,
        dict(scale=trial.scale, cold=trial.cold),
        pitches=trial.pitches,
        dt=trial.dt,
    )
    if not record:
        return result
    trace = np.empty((0, 10))
    if result["status"] != "unseated":
        track = tandem.run(
            mesh,
            mount,
            load_pn_nm=trial.load,
            pitch_ps=trial.pitch,
            pitches=trial.pitches,
            dt=trial.dt,
            scale=trial.scale,
            cold=trial.cold,
            phase=result["initial_phase_teeth"],
        )
        if any(result[k] != v for k, v in track.metrics.items()):
            raise ValueError("Drive did not reproduce its integral")
        trace = track.trace
    return result, trace
