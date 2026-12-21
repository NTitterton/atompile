"""Two pairs of gears on common shafts, with a choice of upper track orientation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nanollm.geometry import Atoms

from . import beam, stack
from .parts import Mesh, Rotor, rotate

SPACING = 100.0
LAYOUTS = ("parallel", "opposed")
HALF_TURN = (1, -1, -1)
CONJUGATE = (1, 1, -1, -1, -1, -1, 1, 1)


def _double(r, angle, height):
    """Rotate the upper copy physically about x, then about its own z axis."""
    n = len(r.atoms)
    if 2 * n >= 1_000_000:
        raise ValueError("Too many sites on a shaft")
    xyz = r.atoms.xyz
    upper = rotate(xyz * HALF_TURN, angle) + [0.0, 0.0, height]
    result = Rotor(
        r.key + ".opposed",
        r.teeth,
        Atoms(np.tile(r.atoms.numbers, 2), np.vstack((xyz, upper))),
        np.vstack((r.bonds, r.bonds + n)),
        r.origin,
    )
    if not math.isclose(result.inertia, 2 * r.inertia, rel_tol=2e-14):
        raise ValueError("Incorrect polar inertia")
    return result


@dataclass(frozen=True)
class Tracks:
    """Stagger and parking offset use tooth pitches. Height is measured in angstroms."""

    orientation: str
    height: float
    stagger: float
    parking: float = 0.0

    def __post_init__(self):
        if self.orientation not in LAYOUTS or not -0.5 <= self.parking <= 0.5:
            raise ValueError("Unknown orientation or parking offset")
        self.parallel()

    @property
    def axial(self):
        return self.height, -self.height

    def parallel(self):
        return stack.Tracks((0, self.stagger), self.axial, SPACING)

    def gap(self, mesh, *, max_error=1.0):
        if self.orientation == "parallel":
            return self.parallel().gap(mesh, max_error=max_error)
        if not 0 <= max_error <= 2:
            raise ValueError("Invalid axial mounting tolerance")
        # The deviation goes in the same direction on both copies of the follower.
        # Bound each track separately to cover driver to follower and hub clearances.
        top = max(
            mesh.driver.atoms.xyz[:, 2].max(),
            mesh.follower.atoms.xyz[:, 2].max() + self.height + max_error,
        )
        return float(SPACING - 2 * top)

    def assemble(self, mesh):
        a, b = mesh.driver, mesh.follower
        if self.orientation == "parallel":
            pair = self.parallel().assemble(mesh)
        else:
            if not self.gap(mesh) > stack.MIN_GAP:
                raise ValueError("Insufficient clearance between tracks")
            # The reference follower angle is pi plus one half tooth.
            pair = Mesh(
                _double(a, self.stagger * a.period, SPACING),
                _double(b, -(1 + self.stagger) * b.period, SPACING - 2 * self.height),
            )
        if self.parking == 0:
            return pair
        return Mesh(
            beam.reorient(pair.driver, self.parking * a.period),
            beam.reorient(pair.follower, -self.parking * b.period),
        )

    def independent(self, mesh, pose, *, scale=1.0):
        """Predict all eight observables from two isolated, upright contact calculations."""
        a, b, d, h = pose
        pa, pb = mesh.driver.period, mesh.follower.period
        a += self.parking * pa
        b -= self.parking * pb
        if self.orientation == "parallel":
            return self.parallel().independent(mesh, (a, b, d, h), scale=scale)
        dz = h - self.height
        if not abs(dz) <= 1.0:
            raise ValueError("Axial error exceeds the clearance bound")
        first, second = mesh.contacts(
            [
                [a, b, d, h],
                [-a - self.stagger * pa, -b + (1 + self.stagger) * pb, d, self.height - dz],
            ],
            scale=scale,
        )
        second *= CONJUGATE
        return np.r_[first[:6] + second[:6], np.minimum(first[6:], second[6:])]
