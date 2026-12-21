"""Recover the four indexed driver assemblies and common follower from the public site tables."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.atlas import referenced
from atompile.snapshot import Snapshot
from nanollm.gears.dynamics import INERTIA_CONVERSION

CLOCKS = (0, 25, 27, 31)
FOLLOWER = -1
SITES = pa.schema(
    dict(
        clock=pa.int16(),
        index=pa.int32(),
        atomic_number=pa.int8(),
        contact=pa.bool_(),
        x_angstrom=pa.float64(),
        y_angstrom=pa.float64(),
        z_angstrom=pa.float64(),
    )
)
BONDS = pa.schema(dict(clock=pa.int16(), i=pa.int32(), j=pa.int32()))


@dataclass(frozen=True)
class Shaft:
    number: np.ndarray
    xyz: np.ndarray
    bonds: np.ndarray
    active: int

    def __post_init__(self):
        n = len(self.number)
        if (
            type(self.active) is not int
            or not 0 < self.active <= n
            or self.number.dtype.kind not in "iu"
            or self.number.shape != (n,)
            or not np.isin(self.number, (1, 6)).all()
            or self.xyz.shape != (n, 3)
            or self.xyz.dtype != np.float64
            or not np.isfinite(self.xyz).all()
            or np.abs(self.xyz).max() > 1000
            or self.bonds.dtype.kind not in "iu"
            or self.bonds.ndim != 2
            or self.bonds.shape[1] != 2
            or not len(self.bonds)
            or (self.bonds < 0).any()
            or (self.bonds >= n).any()
            or (self.bonds[:, 0] >= self.bonds[:, 1]).any()
            or ((self.bonds[:, 0] < self.active) != (self.bonds[:, 1] < self.active)).any()
        ):
            raise ValueError("Inconsistent rotor site or edge data")
        codes = self.bonds[:, 0].astype(np.int64) * n + self.bonds[:, 1]
        if len(np.unique(codes)) != len(self.bonds):
            raise ValueError("Repeated bond")
        degree = np.bincount(self.bonds.reshape(-1), minlength=n)
        if not np.where(self.number == 1, degree == 1, np.isin(degree, (3, 4))).all():
            raise ValueError("Unexpected coordination in CAD connectivity")
        for array in (self.number, self.xyz, self.bonds):
            array.flags.writeable = False

    @property
    def mass(self):
        return np.where(self.number == 1, 1.008, 12.011)

    @property
    def inertia(self):
        return float((self.mass * (self.xyz[:, :2] ** 2).sum(1)).sum()) * INERTIA_CONVERSION

    def packed(self):
        return np.column_stack((self.xyz[: self.active], self.number[: self.active] == 1))

    def tables(self, clock):
        n = len(self.number)
        sites = pa.Table.from_arrays(
            [np.full(n, clock), np.arange(n), self.number, np.arange(n) < self.active, *self.xyz.T],
            schema=SITES,
        )
        bonds = pa.Table.from_arrays([np.full(len(self.bonds), clock), *self.bonds.T], schema=BONDS)
        return sites, bonds


def decode(clock, sites, bonds):
    if (
        sites.schema != SITES
        or bonds.schema != BONDS
        or not len(sites)
        or not len(bonds)
        or any(c.null_count for t in (sites, bonds) for c in t.columns)
        or not np.array_equal(sites["index"].to_numpy(), np.arange(len(sites)))
        or any((t["clock"].to_numpy() != clock).any() for t in (sites, bonds))
    ):
        raise ValueError("Wrong geometry schema or order")
    mask = sites["contact"].to_numpy()
    n = int(mask.sum())
    if not np.array_equal(mask, np.arange(len(mask)) < n):
        raise ValueError("Unexpected passive sites")
    return Shaft(
        sites["atomic_number"].to_numpy(),
        np.column_stack([sites[f"{c}_angstrom"].to_numpy() for c in "xyz"]),
        np.column_stack([bonds[c].to_numpy() for c in "ij"]),
        n,
    )


class Assembly:
    """Aligned raw coordinates. Apply shaft rotations and translations to recover a pose."""

    def __init__(self, folder, *, sha256):
        snap = Snapshot(folder, sha256=sha256)
        clocks = (*CLOCKS, FOLLOWER)
        self.sha256 = snap.sha256

        def read(k):
            parts = list(snap.shards(k, "train"))
            if len(parts) != 1:
                raise ValueError("Expected one geometry file per table")
            name = parts[0][0]
            with pq.ParquetFile(referenced(snap.root, snap.files, name)) as f:
                if f.num_row_groups != len(clocks) or f.metadata.num_rows != parts[0][2]:
                    raise ValueError("Incomplete assembly")
                return [f.read_row_group(i, use_threads=False) for i in range(len(clocks))]

        self.bodies = {
            key: decode(key, sites, bonds)
            for key, sites, bonds in zip(clocks, read("sites"), read("bonds"), strict=True)
        }
        a = self.bodies[0]
        b = self.bodies[FOLLOWER]
        if (len(a.xyz), a.active, len(a.bonds), len(b.xyz), b.active, len(b.bonds)) != (
            72122,
            8236,
            120108,
            126108,
            126108,
            213724,
        ):
            raise ValueError("Different drive assembly")
        for k in CLOCKS[1:]:
            v = self.bodies[k]
            if (
                v.active != a.active
                or not np.array_equal(v.number, a.number)
                or not np.array_equal(v.bonds, a.bonds)
            ):
                raise ValueError("Changed indexed input rotor")
            theta = (32 - k) * (math.pi / 4)
            c, s = math.cos(theta), math.sin(theta)
            rotated = a.xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            if not np.allclose(v.xyz, rotated, atol=1e-11, rtol=0):
                raise ValueError("Wrong input orientation")

    def pair(self, record):
        if record["clock"] not in CLOCKS:
            raise ValueError("Unknown input orientation")
        a = self.bodies[record["clock"]]
        b = self.bodies[FOLLOWER]
        gap = (
            min(a.xyz[: a.active, 2].min(), b.xyz[:, 2].min() + record["axial_angstrom"])
            - a.xyz[a.active :, 2].max()
        )
        if gap <= 3 * 3.4 * 1.05 or any(
            not math.isclose(expected, record[name], rel_tol=3e-14, abs_tol=1e-12)
            for name, expected in (
                ("driver_inertia_ev_ps2", a.inertia),
                ("follower_inertia_ev_ps2", b.inertia),
                ("mass_ev_ps2_a2", float(b.mass.sum()) * INERTIA_CONVERSION),
            )
        ):
            raise ValueError("Invalid flywheel clearance, mass or inertia")
        return a, b
