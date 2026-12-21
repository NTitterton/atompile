"""Build coaxial copies of two atomistic rotors with explicit stagger and axial offsets."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nanollm.geometry import Atoms

from .parts import Mesh, Rotor, rotate

# Same interaction radius and maximum scale margin as the two-track builder.
MIN_GAP = 3 * 3.4 * 1.05


@dataclass(frozen=True)
class Tracks:
    """The first pair uses the input mesh, with its follower translated by axial[0]."""

    stagger: tuple[float, ...]
    axial: tuple[float, ...]
    separation: float = 100.0

    def __post_init__(self):
        if (
            not isinstance(self.stagger, tuple)
            or not isinstance(self.axial, tuple)
            or not 1 <= len(self.stagger) == len(self.axial) <= 8
            or self.stagger[0] != 0
            or not 60 <= self.separation <= 200
            or any(not -1 <= x <= 1 for x in self.stagger)
            or any(not -8 <= x <= 8 for x in self.axial)
        ):
            raise ValueError("Use one to eight tracks starting at zero stagger")

    @classmethod
    def even(cls, count, offset=0.0, *, aligned=False):
        if type(count) is not int or not 1 <= count <= 8 or type(aligned) is not bool:
            raise ValueError("Use one to eight tracks")
        phase = tuple(0.0 if aligned else i / count for i in range(count))
        # The driver is unchanged. Offset the follower symmetrically about its midplane.
        z = tuple(
            offset * (count - 1 - 2 * i) / (count - 1) if count > 1 else offset
            for i in range(count)
        )
        return cls(phase, z)

    def gap(self, mesh, *, max_error=1.0):
        """Lower bound on axial clearance between neighboring planes, including unreached hub atoms."""
        if not 0 <= max_error <= 2:
            raise ValueError("Invalid axial mounting tolerance")
        a = mesh.driver.atoms.xyz[:, 2]
        b = mesh.follower.atoms.xyz[:, 2]
        planes = [
            (min(a.min(), b.min() + h - max_error), max(a.max(), b.max() + h + max_error))
            for h in self.axial
        ]
        return min(
            (
                float(self.separation + lo - hi)
                for (_, hi), (lo, _) in zip(planes[:-1], planes[1:], strict=True)
            ),
            default=None,
        )

    def _build(self, r, driver):
        count = len(self.stagger)
        if count * len(r.atoms) >= 1_000_000:
            raise ValueError("Too many atoms on a single shaft")
        if count == 1:
            return r
        chunks = [r.atoms.xyz]
        edges = [r.bonds]
        for i in range(1, count):
            turn = self.stagger[i] * r.period
            height = i * self.separation
            if not driver:
                turn = -turn
                height += self.axial[i] - self.axial[0]
            chunks.append(rotate(r.atoms.xyz, turn) + [0.0, 0.0, height])
            edges.append(r.bonds + i * len(r.atoms))
        rotor = Rotor(
            f"{r.key}x{count}",
            r.teeth,
            Atoms(np.tile(r.atoms.numbers, count), np.vstack(chunks)),
            np.vstack(edges),
            r.origin,
        )
        if not math.isclose(rotor.inertia, count * r.inertia, rel_tol=2e-14):
            raise ValueError("Polar inertia changed during assembly")
        return rotor

    def assemble(self, mesh):
        gap = self.gap(mesh)
        if gap is not None and not gap > MIN_GAP:
            raise ValueError("Insufficient cross-track clearance")
        return Mesh(self._build(mesh.driver, True), self._build(mesh.follower, False))

    def independent(self, mesh, pose, *, scale=1.0):
        """Predict the aggregate contact by summing isolated pairs at the same angles."""
        a, b, d, h = pose
        if abs(h - self.axial[0]) > 1.0 or not 0.95 <= scale <= 1.05:
            raise ValueError("Pose outside axial or contact tolerance")
        values = np.array(
            [
                mesh.contacts(
                    [
                        a + s * mesh.driver.period,
                        b - s * mesh.follower.period,
                        d,
                        h + z - self.axial[0],
                    ],
                    scale=scale,
                )
                for s, z in zip(self.stagger, self.axial, strict=True)
            ]
        )
        return np.r_[values[:, :6].sum(axis=0), values[:, 6:].min(axis=0)]
