"""Set the tooth register of one rotor in a loaded two-track gear pair."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from nanollm.geometry import Atoms

from . import stack
from .parts import rotate
from .turnover import SPACING


@dataclass(frozen=True)
class IndexedTracks:
    """Shift the upper follower by an integer number of its own pitches before seating."""

    index: int
    height: float = 3.5
    stagger: float = 0.5
    parking = 0.0

    def __post_init__(self):
        if type(self.index) is not int or not 0 <= self.index < 32:
            raise ValueError("Unknown follower index")
        self.base()

    @property
    def axial(self):
        return self.height, -self.height

    def base(self):
        return stack.Tracks((0, self.stagger), self.axial, SPACING)

    def gap(self, mesh, *, max_error=1.0):
        return self.base().gap(mesh, max_error=max_error)

    def rotation(self, mesh):
        if self.index >= mesh.follower.teeth:
            raise ValueError("Index outside the output rotor")
        return (self.index - self.stagger) * mesh.follower.period

    def assemble(self, mesh):
        pair = self.base().assemble(mesh)
        if not self.index:
            return pair
        # Start with the same lower track and shaft. Rotate a fresh copy of
        # the upper rim from the original coordinates, preserving its bonds.
        r = pair.follower
        points = r.atoms.xyz.copy()
        upper = mesh.follower.atoms.xyz
        points[len(upper) :] = rotate(upper, self.rotation(mesh)) + [
            0.0,
            0.0,
            SPACING - 2 * self.height,
        ]
        shifted = replace(r, atoms=Atoms(r.atoms.numbers, points))
        if not math.isclose(r.inertia, shifted.inertia, rel_tol=2e-14):
            raise ValueError("Changed inertia")
        return replace(pair, follower=shifted)

    def independent(self, mesh, pose, *, scale=1.0):
        """Recompute the two contacts in local coordinates, even for a batch of poses."""
        poses = np.asarray(pose, dtype=float)
        if (
            poses.ndim < 1
            or poses.shape[-1] != 4
            or not np.isfinite(poses).all()
            or np.any(np.abs(poses[..., 3] - self.height) > 1)
        ):
            raise ValueError("Invalid two-track pose")
        shift = np.array(
            [self.stagger * mesh.driver.period, self.rotation(mesh), 0.0, -2 * self.height]
        )
        a, b = mesh.contacts(np.stack((poses, poses + shift)), scale=scale)
        return np.concatenate(
            (a[..., :6] + b[..., :6], np.minimum(a[..., 6:], b[..., 6:])), axis=-1
        )
