"""Stationary contact fields, with explicit sites and bonds for every edited rotor."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from nanollm.geometry import Atoms

from . import joint, parts, surface
from . import joint_motion as jm

PROGRAMS = pa.schema(
    {
        "program": pa.int8(),
        "driver_cut": pa.int8(),
        "follower_cut": pa.int8(),
        "field_split": pa.string(),
        "driver_rows": pa.list_(pa.string()),
        "follower_rows": pa.list_(pa.string()),
        "driver_sites": pa.int32(),
        "follower_sites": pa.int32(),
        "driver_inertia_amu_a2": pa.float64(),
        "follower_inertia_amu_a2": pa.float64(),
    }
)
PART = dict(gear=pa.string(), cut=pa.int8())
SITES = pa.schema(
    {
        **PART,
        "site": pa.int32(),
        "atomic_number": pa.int8(),
        "x": pa.float64(),
        "y": pa.float64(),
        "z": pa.float64(),
        "original_site": pa.int32(),
        "cap_parent": pa.int32(),
        "cap_toward": pa.int32(),
    }
)
BONDS = pa.schema({**PART, "left": pa.int32(), "right": pa.int32()})
ADDRESS = dict(
    program=pa.int8(),
    clock=pa.int8(),
    span_angstrom=pa.float64(),
    axial_angstrom=pa.float64(),
    input_teeth=pa.float64(),
    tracking_teeth=pa.float64(),
)
FIELD = pa.schema(
    {**ADDRESS, **dict.fromkeys(parts.OBSERVABLES, pa.float32())},
    metadata={
        b"kind": b"atompile-edited-fields-v1",
        b"menu": joint.MENU_PIN.encode(),
        b"angle": b"tooth pitch",
        b"force": b"on follower in eV/angstrom",
        b"torque": b"eV",
    },
)
SLAB = (13, 192, 49, len(parts.OBSERVABLES))
SIZE = int(np.prod(SLAB[:-1]))
SPLIT = ("train",) * 8 + ("validation",) + ("test",) * 3 + ("validation", "test", "test")


def cutting():
    """Each geometry is stored once. Edit numbers are local to their original rotor."""
    return [(k, c) for i, k in enumerate(joint.KEYS) for c in sorted({p[i] for p in jm.catalog()})]


def geometry():
    banks = joint.parts_bank()
    programs = []
    for m, (a, b) in enumerate(jm.catalog()):
        left, right = banks[0][a], banks[1][b]
        programs.append(
            dict(
                program=m,
                driver_cut=a,
                follower_cut=b,
                field_split=SPLIT[m],
                driver_rows=left.recipe,
                follower_rows=right.recipe,
                driver_sites=len(left.part.atoms),
                follower_sites=len(right.part.atoms),
                driver_inertia_amu_a2=round(left.part.inertia, 6),
                follower_inertia_amu_a2=round(right.part.inertia, 6),
            )
        )
    sites = []
    bonds = []
    for k, c in cutting():
        v = banks[joint.KEYS.index(k)][c]
        a = v.part.atoms
        n = len(a)
        start = len(v.retained)
        r = len(v.caps)
        original = np.r_[v.retained, np.zeros(r, dtype=int)]
        caps = np.concatenate((np.zeros((start, 2), dtype=int), v.caps))
        ended = np.arange(n) >= start

        def identity(size, k=k, c=c):
            return [pa.repeat(pa.scalar(k), size), pa.repeat(pa.scalar(c, type=pa.int8()), size)]

        values = [
            pa.array(original, type=pa.int32(), mask=ended),
            *[pa.array(z, type=pa.int32(), mask=~ended) for z in caps.T],
        ]
        sites.append(
            pa.Table.from_arrays(
                [*identity(n), np.arange(n), a.numbers, *a.xyz.T, *values], schema=SITES
            )
        )
        bonds.append(
            pa.Table.from_arrays([*identity(len(v.part.bonds)), *v.part.bonds.T], schema=BONDS)
        )
    return {
        "programs": pa.Table.from_pylist(programs, schema=PROGRAMS),
        "sites": pa.concat_tables(sites),
        "bonds": pa.concat_tables(bonds),
    }


def small(db, key):
    return pa.Table.from_batches(list(db.batches(key, "train", batch_size=65536)))


def subset(t, k, c):
    return t.filter(pc.and_(pc.equal(t["gear"], k), pc.equal(t["cut"], c)))


class Drawings:
    """Load the small drawing tables once. Positions come directly from this dataset."""

    def __init__(self, db):
        programs, sites, bonds = (small(db, k) for k in ("programs", "sites", "bonds"))
        if programs.schema != PROGRAMS or sites.schema != SITES or bonds.schema != BONDS:
            raise ValueError("Unexpected drawing tables")
        self.pairs = [(r["driver_cut"], r["follower_cut"]) for r in programs.to_pylist()]
        if tuple(self.pairs) != jm.catalog() or programs["program"].to_pylist() != list(
            range(joint.N)
        ):
            raise ValueError("Unexpected edit order")
        self.rotors = {}
        for k, c in cutting():
            a, b = subset(sites, k, c), subset(bonds, k, c)
            if not np.array_equal(a["site"].to_numpy(), np.arange(len(a))):
                raise ValueError("Broken site numbering")
            xyz = np.column_stack([a[z].to_numpy() for z in "xyz"])
            edges = np.column_stack([b[z].to_numpy() for z in ("left", "right")])
            if not np.isfinite(xyz).all() or not 0 <= edges.min() <= edges.max() < len(a):
                raise ValueError("Invalid atom or bond")
            self.rotors[k, c] = parts.Rotor(
                k, parts.PARTS[k][1], Atoms(a["atomic_number"].to_numpy(), xyz), edges, f"{k}:{c}"
            )

    def mesh(self, program):
        if type(program) is not int or not 0 <= program < joint.N:
            raise ValueError("Unknown tooth program")
        a, b = self.pairs[program]
        return parts.Mesh(self.rotors["S8", a], self.rotors["H16", b])

    def place(self, row):
        """Return the two groups of atomic positions, ordered by site within each rotor."""
        mesh = self.mesh(row["program"])
        pose = mesh.poses(
            row["input_teeth"],
            row["clock"] + row["tracking_teeth"],
            row["span_angstrom"],
            row["axial_angstrom"],
        )
        return mesh.place(pose)


@lru_cache(maxsize=1)
def coordinates():
    axial, theta, err = np.meshgrid(
        surface.AXIAL, np.arange(192) / surface.STEPS, surface.DEVIATION, indexing="ij"
    )
    return [pa.array(v.ravel()) for v in (axial, theta, err)]


def address(m, k, i):
    if not 0 <= m < joint.N or k not in surface.CLOCKS or not 0 <= i < 25:
        raise ValueError("Invalid contact address")
    span = round(surface.LOW[joint.PAIR] + 0.25 * i, 4)
    return [
        pa.repeat(pa.scalar(z, type=t), SIZE)
        for z, t in zip((m, k, span), list(ADDRESS.values())[:3], strict=True)
    ] + coordinates()


def block(m, k, i, values):
    if values.shape != SLAB or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Expected a 13 by 192 by 49 field")
    return pa.Table.from_arrays([*address(m, k, i), *values.reshape(SIZE, -1).T], schema=FIELD)


def unpack(table, m, k, i):
    if not FIELD.equals(table.schema, check_metadata=True) or len(table) != SIZE:
        raise ValueError("Different contact table")
    if any(
        not table[name].combine_chunks().equals(v)
        for name, v in zip(ADDRESS, address(m, k, i), strict=True)
    ):
        raise ValueError("Shuffled contact grid or changed installation")
    x = np.column_stack([table[name].to_numpy() for name in parts.OBSERVABLES])
    if not np.isfinite(x).all() or np.min(x[:, 6:]) < 0:
        raise ValueError("Invalid interaction sample")
    return x.reshape(SLAB)


def balance(values, span):
    """Moment of the net inter-rotor force about the first axis plus both axial torques."""
    fy, a, b = (values[..., i].astype(np.float64) for i in (2, 4, 5))
    moment = span * fy
    return float(np.max(np.abs(a + b + moment) / (np.abs(a) + np.abs(b) + np.abs(moment) + 1.0)))


def slabs(db):
    """Stream one complete span at a time. Verify addresses including clock and split."""
    for split in dict.fromkeys(SPLIT):
        expected = [
            (m, k, i)
            for m, s in enumerate(SPLIT)
            if s == split
            for k in surface.CLOCKS
            for i in range(25)
        ]
        entries = db.batches("fields", split, batch_size=SIZE)
        for key, batch in zip(expected, entries, strict=True):
            yield key, unpack(pa.Table.from_batches([batch]), *key)
