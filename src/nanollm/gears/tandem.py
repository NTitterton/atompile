"""Compose independent axial gear tracks on ideal common shafts.

The coordinates of both loaded tracks enter the contact calculation. The
rigid bodies share one angle per shaft. No connecting shaft material is
modeled in this experiment.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from nanollm.geometry import Atoms

from .dynamics import drive
from .kinetic import STATES, assess
from .parts import Mesh, Rotor, rotate


@dataclass(frozen=True)
class Mount:
    span: float
    axial: float
    clock: int
    second: float | None = None
    stagger: float = 0.0
    trim: float = 0.0
    separation: float = 76.0

    def __post_init__(self):
        if (
            not 0 < self.span < 200
            or not 0 <= self.clock < 16
            or abs(self.axial) > 8
            or not 0 <= self.stagger <= 16
            or not -0.08 <= self.trim <= 0.08
            or not 60 <= self.separation <= 100
            or self.second is None
            and (self.stagger or self.trim)
            or self.second is not None
            and not abs(self.second) <= 8
            or not all(v is None or math.isfinite(v) for v in asdict(self).values())
        ):
            raise ValueError("Invalid one- or two-track mounting")

    @property
    def tracks(self):
        return 1 if self.second is None else 2

    def shift(self, dx=0, dz=0):
        return replace(
            self,
            span=self.span + dx,
            axial=self.axial + dz,
            second=self.second + dz if self.second is not None else None,
        )


def double(rotor, angle, dz):
    n = len(rotor.atoms)
    one = rotor.atoms
    two = rotate(one.xyz, angle) + [0, 0, dz]
    atoms = Atoms(np.tile(one.numbers, 2), np.vstack([one.xyz, two]))
    bonds = np.vstack([rotor.bonds, rotor.bonds + n])
    return Rotor(rotor.key + "x2", rotor.teeth, atoms, bonds, rotor.origin)


def assemble(mesh, mount):
    if mount.second is None:
        return mesh
    a, b = mesh.driver, mesh.follower
    # A second contact sees t+s on its driver, and one constraint-consistent
    # rotation of minus s pitches plus an optional small phase bias on its mate.
    z = mount.separation
    za = a.atoms.xyz[:, 2]
    zb = b.atoms.xyz[:, 2]
    planes = [np.r_[za, zb + h] for h in (mount.axial, mount.second)]
    separation = z + planes[1].min() - planes[0].max()
    if separation <= 3 * 3.4 * 1.05:
        raise ValueError("Tracks not provably clear of all cross-track interactions")
    a2 = double(a, mount.stagger * a.period, z)
    b2 = double(b, (-mount.stagger + mount.trim) * b.period, z + mount.second - mount.axial)
    return Mesh(a2, b2)


def composition(mesh, mount):
    pair = assemble(mesh, mount)
    a, b = pair.driver, pair.follower
    numbers = np.r_[a.atoms.numbers, b.atoms.numbers]
    depth = np.ptp(np.r_[a.atoms.xyz[:, 2], b.atoms.xyz[:, 2] + mount.axial])
    return dict(
        tracks=mount.tracks,
        atoms=len(numbers),
        mass_da=float(np.where(numbers == 6, 12.011, 1.008).sum()),
        axial_extent_angstrom=float(depth),
        follower_inertia_amu_a2=b.inertia,
    )


def run(mesh, mount, **kwargs):
    return drive(assemble(mesh, mount), mount.span, mount.axial, mount.clock, fast=True, **kwargs)


def evaluate(mesh, mount, brief, case, *, pitches=2, dt=0.02, phase=None):
    shifted = mount.shift(case.get("span_delta", 0), case.get("axial_delta", 0))
    period = case.get("pitch_ps", brief.pitch)
    cold = case.get("cold", False)
    step = case.get("dt_ps", dt)
    try:
        motion = run(
            mesh,
            shifted,
            load_pn_nm=case.get("load_pn_nm", brief.load),
            pitch_ps=period,
            pitches=pitches,
            dt=step,
            cold=cold,
            scale=case.get("scale", 1.0),
            phase=0.0 if case.get("as_placed") else phase,
        )
    except ValueError as err:
        if str(err) not in {
            "No initial collision-free mesh",
            "Initial load is outside the engagement",
            "Unresolved initial load",
        }:
            raise
        return dict(
            status="unseated",
            reason=str(err),
            admissible=False,
            accurate=False,
            utility=-1.0,
            steps=0,
        )
    m = motion.metrics
    obs = {
        key: np.asarray(value if value is not None else np.nan)
        for key, value in m.items()
        if key not in ("mesh", "status")
    }
    obs["state"] = np.asarray(STATES.index(m["status"]))
    obs["completion"] = np.asarray(m["steps"] / math.ceil(period * (pitches + 0.5 * cold) / step))
    score, valid, accurate = assess(obs, brief.support, brief.goal)
    m.update(admissible=bool(valid), accurate=bool(accurate), utility=float(score))
    return m
