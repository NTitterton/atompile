"""Finite, hydrogen-terminated nanotubes. The cylinder axis is +z and units are Å."""

from dataclasses import dataclass
from functools import lru_cache
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

CC = 1.42
CH = 1.09


@dataclass(frozen=True, order=True)
class Tube:
    """Each band contains 2n carbon atoms. A = armchair (n,n), Z = zigzag (n,0)."""

    kind: str
    n: int
    bands: int

    def __post_init__(self):
        if self.kind not in ("A", "Z") or not 4 <= self.n <= 64 or not 2 <= self.bands <= 64:
            raise ValueError("Expected A or Z, 4..64 units per ring and 2..64 bands")

    @property
    def radius(self) -> float:
        return (3 if self.kind == "A" else sqrt(3)) * CC * self.n / (2 * pi)

    @property
    def key(self) -> str:
        return f"{self.kind}{self.n}x{self.bands}"

    @property
    def size(self) -> int:
        return 2 * self.n * (self.bands + (2 if self.kind == "A" else 1))

    @property
    def span(self) -> float:
        """End-to-end distance between carbon planes."""
        if self.kind == "A":
            return (self.bands - 1) * sqrt(3) / 2 * CC
        return (1.5 * self.bands - 1) * CC

    @classmethod
    def parse(cls, key: str) -> "Tube":
        n, bands = key[1:].split("x")
        t = cls(key[0], int(n), int(bands))
        if t.key != key:
            raise ValueError(f"Noncanonical tube ID {key!r}")
        return t


@dataclass(frozen=True)
class Atoms:
    numbers: np.ndarray
    xyz: np.ndarray

    def __len__(self):
        return len(self.numbers)

    def shifted(self, shift) -> "Atoms":
        return Atoms(self.numbers, self.xyz + shift)


@lru_cache(maxsize=1024)
def build(tube: Tube) -> Atoms:
    """Roll a strip of honeycomb lattice. Complete twofold rim sites with one H."""
    n, k, radius = tube.n, tube.bands, tube.radius
    ring = 2 * pi * np.arange(n) / n
    c, h = [], []

    def plane(angle, z, tangent=0.0):
        x, y = np.cos(angle), np.sin(angle)
        return np.column_stack((radius * x - tangent * y, radius * y + tangent * x, np.full(n, z)))

    if tube.kind == "A":
        dz = sqrt(3) / 2
        for i in range(k):
            for j in (0, 1):
                angle = ring + (i % 2 / 2 + j / 3) * (2 * pi / n)
                z = i * CC * dz
                c.append(plane(angle, z))
                if i in (0, k - 1):
                    h.append(plane(angle, z + (-1 if i == 0 else 1) * CH * dz, (j - 0.5) * CH))
    else:
        for i in range(k):
            for j in (0, 1):
                angle = ring + (i + j) % 2 * pi / n
                z = (1.5 * i + 0.5 * j) * CC
                c.append(plane(angle, z))
                if (i, j) in ((0, 0), (k - 1, 1)):
                    h.append(plane(angle, z + (-1 if j == 0 else 1) * CH))
    xyz = np.vstack(c + h)
    xyz[:, 2] -= tube.span / 2
    numbers = np.where(np.arange(len(xyz)) < 2 * n * k, 6, 1).astype(np.int8)
    xyz.flags.writeable = numbers.flags.writeable = False
    return Atoms(numbers, xyz)


def bonds(atoms: Atoms) -> np.ndarray:
    """Distance graph for generated tubes, with explicit coordination and length checks."""
    edges = cKDTree(atoms.xyz).query_pairs(1.65, output_type="ndarray")
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    distances = np.linalg.norm(atoms.xyz[edges[:, 0]] - atoms.xyz[edges[:, 1]], axis=1)
    sums = atoms.numbers[edges].sum(axis=1)
    if (
        np.any(sums == 2)
        or np.any(np.abs(distances - np.where(sums == 12, CC, CH)) > 0.06)
        or not np.array_equal(
            np.bincount(edges.ravel(), minlength=len(atoms)), np.where(atoms.numbers == 6, 3, 1)
        )
    ):
        raise ValueError("Broken sp² carbon / hydrogen geometry")
    return edges


@dataclass(frozen=True, order=True)
class Bearing:
    shaft: Tube
    sleeve: Tube
    register: float = 0.0  # shaft centre z relative to sleeve in Å

    def __post_init__(self):
        if not 2.6 <= self.gap <= 5.0 or not np.isfinite(self.register) or abs(self.register) > 5:
            raise ValueError("Unphysical wall gap or register")

    @property
    def gap(self):
        return self.sleeve.radius - self.shaft.radius

    @property
    def key(self):
        z = float(self.register)
        offset = str(int(z)) if z.is_integer() else repr(z)
        return f"{self.shaft.key}_{self.sleeve.key}_{offset}"

    @classmethod
    def parse(cls, key: str) -> "Bearing":
        shaft, sleeve, register = key.split("_")
        obj = cls(Tube.parse(shaft), Tube.parse(sleeve), float(register))
        if obj.key != key:
            raise ValueError(f"Noncanonical bearing ID {key!r}")
        return obj

    def parts(self) -> tuple[Atoms, Atoms]:
        return build(self.shaft).shifted([0, 0, self.register]), build(self.sleeve)

    def write_xyz(self, path: Path):
        a, b = self.parts()
        with path.open("w") as f:
            print(len(a) + len(b), file=f)
            print(f"{self.key} angstrom, first {len(a)} atoms shaft, remaining sleeve", file=f)
            for part in (a, b):
                for z, (x, y, h) in zip(part.numbers, part.xyz, strict=True):
                    print(f"{'C' if z == 6 else 'H'} {x:.9f} {y:.9f} {h:.9f}", file=f)
