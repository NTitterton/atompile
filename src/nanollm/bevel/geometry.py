"""Recover the recorded pieces in world coordinates, preserving the as-drawn offsets."""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from atompile import resources
from nanollm import reference
from nanollm.gears.dynamics import INERTIA_CONVERSION

PATH = "spur gears/90_deg_spur_gear_sing_sup.mmp"
RAW = "f0552ef71ab8a6cd96785b841b91042ba515eadefe4d6875b84516f2b2199c2f"
CAD = resources.DRIVE_PREVIEW.parents[1] / "bevel" / "right-angle.mmp.gz"
PITCH = np.pi / 4
LIMIT = 3 * 3.4
SKIN = 0.85


def raw():
    with gzip.open(CAD, "rb") as f:
        data = f.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != RAW:
        raise ValueError("Different right-angle assembly")
    return data


def basis(x, hydrogen, center, axis):
    """A row is c, p, q, h. At angle t its position is c+p cos(t)+q sin(t)."""
    c = center + ((x - center) @ axis)[:, None] * axis
    p = x - c
    return np.column_stack([c, p, np.cross(axis, p), hydrogen]).round(12)


def positions(block, angle):
    return block[:, :3] + block[:, 3:6] * np.cos(angle) + block[:, 6:9] * np.sin(angle)


def translated(block, delta):
    b = block.copy()
    b[:, :3] += delta
    return b


def mass(z):
    return np.where(z == 1, 1.008, 12.011)


@dataclass(frozen=True)
class Piece:
    center: np.ndarray
    axis: np.ndarray
    tube: np.ndarray
    gear: np.ndarray
    tube_ids: np.ndarray
    gear_ids: np.ndarray
    inertia: float
    radius: float
    harmonic: float

    @classmethod
    def recover(cls, xyz, z, chunks, i):
        tube_ids = np.flatnonzero(chunks == 1 - i)
        gear_ids = np.flatnonzero(chunks == 2 + i)
        tube = xyz[tube_ids]
        rotor = xyz[gear_ids]
        # The short, wide tube has its smallest variance along its axis.
        center = tube.mean(0).round(12)
        v, U = np.linalg.eigh(np.cov(tube.T))
        axis = (U[:, 0] * np.sign(U[2 - i, 0])).round(12)
        axis /= np.linalg.norm(axis)
        if v[0] * 4 > v[1] or axis[2 - i] < 0.99:
            raise ValueError("Unresolved shaft direction")
        gear = basis(rotor, z[gear_ids] == 1, center, axis)
        r = np.linalg.norm(gear[:, 3:6], axis=1)
        side = np.cross(axis, [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        normal = np.cross(axis, side)
        rim = gear[r >= np.quantile(r, 0.9), 3:6]
        harmonic = abs(np.mean(np.exp(8j * np.arctan2(rim @ normal, rim @ side))))
        if harmonic < 0.75:
            raise ValueError("Weak eight-tooth harmonic")
        stator = np.column_stack([tube, np.zeros((len(tube), 6)), z[tube_ids] == 1])
        inertia = INERTIA_CONVERSION * float(mass(z[gear_ids]) @ (r * r))
        return cls(
            center, axis, stator, gear, tube_ids, gear_ids, inertia, float(r.max()), float(harmonic)
        )


def projection_gap(a, b, axis):
    """Distance between disjoint axial intervals, or zero for overlap."""

    def bounds(block):
        center = block[:, :3] @ axis
        radius = np.hypot(block[:, 3:6] @ axis, block[:, 6:9] @ axis)
        return (center - radius).min(), (center + radius).max()

    x, y = bounds(a), bounds(b)
    return float(max(x[0] - y[1], y[0] - x[1], 0.0))


def candidates(a, b, axis):
    """Drop only rings that cannot approach the other body's rotation cylinder."""
    lo, hi = (b[:, :3] @ axis).min(), (b[:, :3] @ axis).max()
    center = a[:, :3] @ axis
    reach = np.hypot(a[:, 3:6] @ axis, a[:, 6:9] @ axis) + LIMIT + SKIN + 1e-7
    return a[(center + reach >= lo) & (center - reach <= hi)]


@dataclass(frozen=True)
class Mount:
    drive: float = 0.0
    output: float = 0.0
    lateral: float = 0.0

    def __post_init__(self):
        if any(
            type(x) not in (int, float) or not np.isfinite(x) or abs(x) > 4.0
            for x in (self.drive, self.output, self.lateral)
        ):
            raise ValueError("Use finite mounting adjustments in the range ±4 Å")


@dataclass(frozen=True)
class Assembly:
    xyz: np.ndarray
    numbers: np.ndarray
    chunks: np.ndarray
    bonds: np.ndarray
    drive: Piece
    output: Piece
    normal: np.ndarray

    def offsets(self, mount):
        return (
            self.drive.axis * mount.drive,
            -self.output.axis * mount.output + self.normal * mount.lateral,
        )

    def separation(self, mount):
        """Lower bounds on all three omitted contacts, for every rotation."""
        a, b = self.drive, self.output
        da, db = self.offsets(mount)
        ca, cb = translated(a.gear, da), translated(b.gear, db)
        # Include all possible rotations of both tubes about their own axes.
        sa, sb = [
            translated(basis(p.tube[:, :3], p.tube[:, 9], p.center, p.axis), z)
            for p, z in ((a, da), (b, db))
        ]
        return dict(
            drive_other_support=projection_gap(ca, sb, a.axis),
            output_other_support=projection_gap(cb, sa, b.axis),
            supports=max(projection_gap(sa, sb, v) for v in (a.axis, b.axis)),
        )

    def meshing(self, mount, *, trim=True):
        if min(self.separation(mount).values()) <= LIMIT + 1e-6:
            raise ValueError("Cannot exclude contact with the opposite support")
        da, db = self.offsets(mount)
        a, b = translated(self.drive.gear, da), translated(self.output.gear, db)
        if not trim:
            return a, b
        return candidates(a, b, self.output.axis), candidates(b, a, self.drive.axis)

    def pose(self, mount, alpha, beta):
        x = np.empty_like(self.xyz)
        for gear, d, t in zip(
            (self.drive, self.output), self.offsets(mount), (alpha, beta), strict=True
        ):
            x[gear.gear_ids] = positions(gear.gear, t) + d
            x[gear.tube_ids] = self.xyz[gear.tube_ids] + d
        return x

    def summary(self):
        def stats(piece):
            return dict(
                center=piece.center.tolist(),
                axis=piece.axis.tolist(),
                extent=piece.radius,
                inertia=piece.inertia,
                harmonic=piece.harmonic,
                rotor=int(len(piece.gear_ids)),
                shaft=int(len(piece.tube_ids)),
            )

        a, b = self.drive, self.output
        return dict(
            atoms=len(self.xyz),
            bonds=len(self.bonds),
            carbon=int((self.numbers == 6).sum()),
            hydrogen=int((self.numbers == 1).sum()),
            drive=stats(a),
            output=stats(b),
            angle_degrees=float(np.degrees(np.arccos(a.axis @ b.axis))),
            lateral_angstrom=float((b.center - a.center) @ self.normal),
            minimum_separation=self.separation(Mount()),
        )


@lru_cache(maxsize=1)
def assembly():
    row = reference.parse_mmp(raw(), PATH)
    chunks = np.array(row["chunk"], np.int8)
    xyz = np.array(row["positions_angstrom"])
    z = np.array(row["atomic_numbers"], np.int8)
    bonds = np.array(row["bond_index"], np.int32)
    anchor, drive = map(np.array, row["set_indices"])
    if (
        row["n_placeholders"]
        or row["unusual_edge_count"]
        or list(row["chunk_names"]) != ["Nanotube2", "Nanotube2", "bevel gear 1", "bevel gear 2"]
        or np.bincount(chunks).tolist() != [252, 252, 4794, 4794]
        or not np.isin(z, [1, 6]).all()
        or not np.isfinite(xyz).all()
        or bonds.shape != (14810, 2)
        or np.any(chunks[bonds[:, 0]] != chunks[bonds[:, 1]])
        or row["set_names"] != ["anchor", "moveme"]
        or np.bincount(chunks[anchor]).tolist() != [56, 56]
        or len(drive) != 435
        or not (chunks[drive] == 2).all()
    ):
        raise ValueError("Unexpected anchor, drive, atom or bond record")
    a, b = [Piece.recover(xyz, z, chunks, i) for i in range(2)]
    normal = np.cross(a.axis, b.axis)
    normal /= np.linalg.norm(normal)
    for obj in (a, b):
        for arr in vars(obj).values():
            if isinstance(arr, np.ndarray):
                arr.flags.writeable = False
    for arr in (xyz, z, chunks, bonds, normal):
        arr.flags.writeable = False
    return Assembly(xyz, z, chunks, bonds, a, b, normal)
