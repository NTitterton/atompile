"""Align complete CAD rotors by the axis and tooth harmonic, never by the evaluation score."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..geometry import Atoms

LIBRARY = Path(__file__).with_name("_contact.so")
REFERENCE = Path("artifacts/atompile/reference.parquet")
PARTS = {
    "P6": ("Diamondback Blocks/3nm_6tooth_pinion.mmp", 6),
    "B8": ("8 tooth gear/8T_gear.mmp", 8),
    "S8": ("Diamondback Blocks/8T_gear.mmp", 8),
    "S16": ("Diamondback Blocks/16T_gear.mmp", 16),
    "H16": ("Diamondback Blocks/16T_gear_hex.mmp", 16),
    "S32": ("Diamondback Blocks/32T_gear.mmp", 32),
}
# energy, force on B, axial torques about the two axes, closest interacting pair.
OBSERVABLES = (
    "energy_ev",
    "fx_ev_a",
    "fy_ev_a",
    "fz_ev_a",
    "drive_ev",
    "output_ev",
    "distance_a",
    "r_over_sigma",
)


def rotate(xyz, angle):
    c, s = np.cos(angle), np.sin(angle)
    return xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


@dataclass(frozen=True)
class Rotor:
    key: str
    teeth: int
    atoms: Atoms
    bonds: np.ndarray
    origin: str

    @property
    def radius(self):
        return float(np.linalg.norm(self.atoms.xyz[:, :2], axis=1).max())

    @property
    def inertia(self):
        """Polar moment in amu A^2."""
        return float(
            (
                np.where(self.atoms.numbers == 1, 1.008, 12.011)
                * (self.atoms.xyz[:, :2] ** 2).sum(1)
            ).sum()
        )

    @property
    def period(self):
        return 2 * np.pi / self.teeth

    def placed(self, angle, shift=(0.0, 0.0, 0.0)):
        return Atoms(self.atoms.numbers, rotate(self.atoms.xyz, angle) + shift)


@lru_cache(maxsize=24)
def cad(key, reference=REFERENCE):
    path, teeth = PARTS[key]
    file = pq.ParquetFile(reference)
    ids = file.read(columns=["source_path"])["source_path"].to_pylist()
    index = ids.index(path)
    if file.num_row_groups != len(ids):
        raise ValueError("Expected one CAD assembly per row group")
    r = file.read_row_group(index).to_pylist()[0]
    if r["elements"] != [1, 6] or r["n_placeholders"] or r["source_path"] != path:
        raise ValueError("Expected a complete hydrocarbon rotor")
    xyz = np.array(r["positions_angstrom"], dtype=float)
    z = np.array(r["atomic_numbers"], dtype=np.int8)
    # The CAD z axis is the shaft. Align the z origin to the rim, not the projecting hub.
    xyz -= xyz.mean(axis=0)
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    rim = radius >= np.quantile(radius, 0.9)
    xyz[:, 2] -= xyz[rim, 2].mean()
    angle = np.arctan2(xyz[rim, 1], xyz[rim, 0])
    moment = np.mean(np.exp(1j * teeth * angle))
    if abs(moment) < 0.65:
        raise ValueError("Weak tooth harmonic")
    xyz = rotate(xyz, -np.angle(moment) / teeth)
    edges = np.asarray(r["bond_index"], dtype=int)
    xyz.flags.writeable = z.flags.writeable = edges.flags.writeable = False
    return Rotor(key, teeth, Atoms(z, xyz), edges, r["id"])


@lru_cache(maxsize=1)
def kernel():
    fn = ctypes.CDLL(str(LIBRARY)).contacts
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ptr, ctypes.c_int, ptr, ctypes.c_int, ptr, ctypes.c_double, ptr]
    fn.restype = ctypes.c_int
    return fn


def packing(atoms):
    if (
        not 0 < len(atoms) < 1_000_000
        or atoms.xyz.shape != (len(atoms), 3)
        or atoms.numbers.shape != (len(atoms),)
    ):
        raise ValueError("Invalid particle array")
    if not np.isin(atoms.numbers, [1, 6]).all() or not np.isfinite(atoms.xyz).all():
        raise ValueError("Expected finite C/H coordinates")
    return np.ascontiguousarray(np.column_stack((atoms.xyz, atoms.numbers == 1)), dtype=np.float64)


@dataclass(frozen=True)
class Mesh:
    driver: Rotor
    follower: Rotor

    @property
    def key(self):
        return f"{self.driver.key}-{self.follower.key}"

    @property
    def ratio(self):
        return self.driver.teeth / self.follower.teeth

    def poses(self, turn, error, distance, axial):
        """turn and error use tooth pitches. Shaft separation and axial offset in Å."""
        alpha = np.asarray(turn) * self.driver.period
        beta = np.pi + self.follower.period * (0.5 - np.asarray(turn) + np.asarray(error))
        return np.stack(np.broadcast_arrays(alpha, beta, distance, axial), axis=-1)

    def place(self, pose):
        alpha, beta, d, h = pose
        return self.driver.placed(alpha), self.follower.placed(beta, [d, 0, h])

    def contacts(self, poses, *, scale=1.0):
        poses = np.ascontiguousarray(poses, dtype=np.float64)
        if not 0.95 <= scale <= 1.05 or poses.shape[-1] != 4 or not np.isfinite(poses).all():
            raise ValueError("Invalid pose grid or contact width")
        flat = poses.reshape(-1, 4)
        if np.any(flat[:, 2] <= 0) or np.any(np.abs(flat) > 1e5) or not 0 < len(flat) < 100_000_000:
            raise ValueError("Invalid pose count or domain")
        a, b = packing(self.driver.atoms), packing(self.follower.atoms)
        result = np.empty((len(flat), 8))
        if kernel()(len(a), a, len(b), b, len(flat), flat, scale, result):
            raise ValueError("Unsupported radius, width or workspace")
        return result.reshape(poses.shape[:-1] + (8,))

    @classmethod
    def parse(cls, key, reference=REFERENCE):
        a, b = key.split("-")
        return cls(cad(a, reference), cad(b, reference))
