"""Recover an indexed H16 from two stock rotor tables and original carbon indices.

The order of atoms, bonds and caps matters to the archived numerical solver.
No machine model, external force program or checkout of the source CAD is needed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PIN = "459ea1f4ce91238e63c66e24e1d3de9f46efc355d7fee7361b5bb1740169f395"
S8 = "8dda0809d3ba7930da08205a4c0b26ef0898ab212f22cf4f033f421a90fe8954"
H16 = "77809178b14bb9579765533a94529e09a2e508d1d0582a2674f52418671badb5"
LENGTH = 1.095
MASS = 115_570_736


def load(path=Path("reports/tooth-recipe.json")):
    file = Path(path)
    if file.is_symlink() or not file.is_file() or file.stat().st_size > 64000:
        raise ValueError("Expected a bounded recipe")
    with file.open("rb") as stream:
        return parse(stream.read(64001))


def parse(raw):
    if type(raw) is not bytes or len(raw) > 64000 or hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Different cut table")
    return json.loads(raw)


def digits(word):
    if type(word) is not str or len(word) != 16 or set(word) - set("0123"):
        raise ValueError("Use exactly 16 digits from 0 through 3")
    return np.array(list(word), dtype=np.int64)


@dataclass(frozen=True)
class Structure:
    """Element numbers, local Cartesian coordinates in angstrom and zero-based bonds."""

    numbers: np.ndarray
    xyz: np.ndarray
    bonds: np.ndarray

    def __post_init__(self):
        n = len(self.numbers)
        z, x, e = self.numbers, self.xyz, self.bonds
        if (
            not n
            or z.shape != (n,)
            or z.dtype.kind not in "iu"
            or not np.isin(z, (1, 6)).all()
            or x.shape != (n, 3)
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or e.ndim != 2
            or e.shape[1] != 2
            or e.dtype.kind not in "iu"
            or not len(e)
            or e.min() < 0
            or e.max() >= n
            or np.any(e[:, 0] == e[:, 1])
        ):
            raise ValueError("Invalid rotor or bond array")
        degree = np.bincount(e.ravel().astype(np.int64), minlength=n)
        # The intact S8 stock graph has 864 degree-three carbons. Do not
        # invent missing atoms or infer bond orders from this neighbor list.
        if not np.array_equal(degree, np.where(z == 6, 4, 1)) and (
            self.signature() != S8 or np.sum((degree == 3) & (z == 6)) != 864
        ):
            raise ValueError("Changed carbon or hydrogen coordination")
        for arr in (z, x, e):
            arr.flags.writeable = False

    @classmethod
    def read(cls, row):
        z = np.array(row["atomic_numbers"])
        e = np.array(row["bond_index"])
        return cls(z, np.array(row["positions_angstrom"]), e)

    @property
    def mass_mDa(self):
        return int(np.where(self.numbers == 1, 1008, 12011).sum())

    def signature(self):
        h = hashlib.sha256()
        for x, dtype in ((self.numbers, "<i2"), (self.xyz, "<f8"), (self.bonds, "<i8")):
            h.update(np.ascontiguousarray(x, dtype=dtype).tobytes())
        return h.hexdigest()


def remove(stock, carbon):
    """Remove specified carbons and their attached H. Cap retained bonds in index order."""
    z, x, edges = stock.numbers, stock.xyz, stock.bonds
    if (
        carbon.ndim != 1
        or carbon.dtype.kind not in "iu"
        or not len(carbon)
        or carbon.min() < 0
        or carbon.max() >= len(z)
        or not np.all(z[carbon] == 6)
        or len(np.unique(carbon)) != len(carbon)
    ):
        raise ValueError("Invalid carbon list")
    gone = np.zeros(len(z), dtype=bool)
    gone[carbon] = True
    u, v = edges.T
    gone[v[(z[v] == 1) & gone[u]]] = True
    gone[u[(z[u] == 1) & gone[v]]] = True
    cut = gone[u] ^ gone[v]
    left, right = u[cut], v[cut]
    a, b = np.where(gone[left], right, left), np.where(gone[left], left, right)
    if not len(a) or len(np.unique(b)) != len(b) or np.any(z[a] != 6) or np.any(z[b] != 6):
        raise ValueError("Invalid termination sites")
    order = np.lexsort((b, a))
    a, b = a[order], b[order]
    vector = x[b] - x[a]
    distance = np.linalg.norm(vector, axis=1)
    if not np.all(distance > LENGTH):
        raise ValueError("Invalid bond length")
    caps = x[a] + LENGTH * vector / distance[:, None]
    kept = np.flatnonzero(~gone)
    remap = np.full(len(z), -1, dtype=np.int64)
    remap[kept] = np.arange(len(kept))
    links = remap[edges[~(gone[u] | gone[v])]]
    hydrogens = np.arange(len(kept), len(kept) + len(a))
    bonds = np.vstack((links, np.column_stack((remap[a], hydrogens))))
    result = Structure(
        np.r_[z[kept], np.ones(len(caps), dtype=z.dtype)], np.vstack((x[kept], caps)), bonds
    )
    return result, remap


@dataclass(frozen=True)
class Library:
    driver: Structure
    stock: Structure
    band: np.ndarray
    core: np.ndarray
    references: dict

    def follower(self, word):
        """The teeth are cut first. Remap the common body cut to the new atom order."""
        selected = self.band[np.arange(16), digits(word)].ravel()
        rim, index = remove(self.stock, selected)
        gear, _ = remove(rim, index[self.core])
        if gear.mass_mDa + self.driver.mass_mDa != MASS:
            raise ValueError("Changed moving mass")
        return gear

    def verify(self):
        for name, sha in self.references.items():
            if self.follower(name).signature() != sha:
                raise ValueError("Changed reference " + name)
        return len(self.references)


def library(driver, follower, recipe):
    """Use rows from either rotors/geometry table. Verify both stock signatures."""
    stock = Structure.read(follower)
    motor = Structure.read(driver)
    if (
        motor.signature() != S8
        or stock.signature() != H16
        or recipe["driver"] != S8
        or recipe["follower"] != H16
        or recipe["version"] != "tooth-recipe-1"
        or recipe["cap_A"] != LENGTH
        or recipe["pair_mDa"] != MASS
        or recipe["mask"] != [451, 707, 835, 899]
    ):
        raise ValueError("These are not the registered stock parts or cuts")
    # Require the whole record, including checks on the original ordering.
    raw = (
        json.dumps(recipe, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    checked = parse(raw)
    band, core = np.asarray(checked["ring"]), np.asarray(checked["core"])
    if band.shape != (16, 4, 24) or core.shape != (1744,) or len(checked["references"]) != 133:
        raise ValueError("Expected 64 tooth options and one interior")
    band.flags.writeable = False
    core.flags.writeable = False
    return Library(motor, stock, band, core, checked["references"])


def from_tables(db, recipe=None):
    """Select only the S8 and intact H16 parts. Leave the other variants aside."""
    stock = {}
    for batch in db.batches("rotors", "geometry"):
        for row in batch.to_pylist():
            key = row.get("id", row.get("gear"))
            if key in ("S8", "intact"):
                if key in stock:
                    raise ValueError("Repeated stock rotor")
                stock[key] = row
    if set(stock) != {"S8", "intact"}:
        raise ValueError("Missing original S8 or H16")
    return library(stock["S8"], stock["intact"], load() if recipe is None else recipe)
