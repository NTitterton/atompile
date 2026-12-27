"""An atom inventory and initial-pose reader for any of the 44 × 44 gear assemblies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from nanollm.gears import beam, joint, parts
from nanollm.gears import edited_fields as ef
from nanollm.geometry import Atoms

from . import features

ROTORS = pa.schema(
    {
        **ef.PART,
        "teeth": pa.int8(),
        "rows": pa.list_(pa.string()),
        "key": pa.string(),
        "sites": pa.int32(),
        "bonds": pa.int32(),
        "inertia_amu_a2": pa.float64(),
        "radius_angstrom": pa.float64(),
        "features": pa.list_(pa.float64()),
    }
)
KEYS = joint.KEYS


def entries():
    for i, bank in enumerate(joint.parts_bank()):
        for j, cut in enumerate(features.codes()[i]):
            yield KEYS[i], cut, bank[cut], features.geometry(i)[j]


def geometry():
    """Original site numbers refer to the matching cut-zero rotor, before capping."""
    names = []
    atoms = []
    bonds = []
    for gear, cut, v, vector in entries():
        part = v.part
        sites = part.atoms
        ids = np.arange(len(sites))
        left = np.arange(len(v.retained))
        caps = np.asarray(v.caps, dtype=np.int32).reshape(-1, 2)
        if len(left) + len(caps) != len(sites):
            raise ValueError("Changed number of capping atoms")
        names.append(
            dict(
                gear=gear,
                cut=cut,
                teeth=part.teeth,
                rows=list(v.recipe),
                key=part.key,
                sites=len(sites),
                bonds=len(part.bonds),
                inertia_amu_a2=part.inertia,
                radius_angstrom=part.radius,
                features=vector.tolist(),
            )
        )

        def prefix(n, gear=gear, cut=cut):
            return [pa.repeat(pa.scalar(gear), n), pa.repeat(pa.scalar(cut, pa.int8()), n)]

        def padded(values, missing, first=False):
            factors = (pa.array(values, pa.int32()), pa.nulls(missing, pa.int32()))
            return pa.concat_arrays(list(reversed(factors)) if first else list(factors))

        atoms.append(
            pa.Table.from_arrays(
                [
                    *prefix(len(sites)),
                    ids,
                    sites.numbers,
                    *sites.xyz.T,
                    padded(v.retained, len(caps)),
                    *(padded(z, len(left), True) for z in caps.T),
                ],
                schema=ef.SITES,
            )
        )
        bonds.append(
            pa.Table.from_arrays([*prefix(len(part.bonds)), *part.bonds.T], schema=ef.BONDS)
        )
    return dict(
        rotors=pa.Table.from_pylist(names, schema=ROTORS),
        sites=pa.concat_tables(atoms),
        bonds=pa.concat_tables(bonds),
    )


def rotor(record, sites, bonds):
    n = record["sites"]
    if (
        len(sites) != n
        or not np.array_equal(sites["site"].to_numpy(), np.arange(n))
        or len(bonds) != record["bonds"]
        or (record["gear"], record["teeth"]) not in (("S8", 8), ("H16", 16))
    ):
        raise ValueError("Unrecognized gear or numbering")
    xyz = np.column_stack([sites[z].to_numpy() for z in "xyz"])
    numbers = sites["atomic_number"].to_numpy()
    edges = np.column_stack([bonds[z].to_numpy() for z in ("left", "right")])
    if (
        not np.isfinite(xyz).all()
        or not np.isin(numbers, [1, 6]).all()
        or not 0 <= edges.min() <= edges.max() < n
        or np.any(edges[:, 0] == edges[:, 1])
    ):
        raise ValueError("Invalid atom or bond")
    v = parts.Rotor(
        record["key"],
        record["teeth"],
        Atoms(numbers, xyz),
        edges,
        f"{record['gear']}:{record['cut']}",
    )
    if not np.allclose(
        [v.radius, v.inertia],
        [record["radius_angstrom"], record["inertia_amu_a2"]],
        rtol=1e-10,
        atol=1e-10,
    ):
        raise ValueError("Stored dimensions disagree")
    return v


@dataclass(eq=False)
class Drawings:
    """Read local drawings without the original CAD archive or any training weights."""

    parts_by_cut: dict

    @classmethod
    def open(cls, db):
        return cls.read(*(ef.small(db, k) for k in ("rotors", "sites", "bonds")))

    @classmethod
    def read(cls, records, sites, bonds):
        if (records.schema, sites.schema, bonds.schema) != (ROTORS, ef.SITES, ef.BONDS):
            raise ValueError("Unexpected rotor schema")
        result = {}
        a = b = 0
        for row in records.to_pylist():
            key = (row["gear"], row["cut"])
            sub = sites.slice(a, row["sites"])
            edges = bonds.slice(b, row["bonds"])
            a += len(sub)
            b += len(edges)
            if key in result or any(len(ef.subset(t, *key)) != len(t) for t in (sub, edges)):
                raise ValueError("Changed rotor order or duplicated drawing")
            result[key] = rotor(row, sub, edges)
        if (
            a != len(sites)
            or b != len(bonds)
            or any(sum(k == gear for k, _ in result) != 44 for gear in KEYS)
        ):
            raise ValueError("Incomplete inventory")
        return cls(result)

    def driver(self, cut, start):
        v = self.parts_by_cut["S8", cut]
        return beam.reorient(v, v.period * start) if start else v

    def pose(self, row):
        """Apply the initial tooth rotation and measured phase in world coordinates."""
        if row["status"] == "unseated" or row["initial_phase_teeth"] is None:
            raise ValueError("No seated pose")
        tooth = row["start"]
        if type(tooth) is not int or tooth not in range(8):
            raise ValueError("Invalid starting tooth")
        mesh = parts.Mesh(
            self.driver(row["driver_cut"], tooth), self.parts_by_cut["H16", row["follower_cut"]]
        )
        phase = row["initial_phase_teeth"]
        if (
            mesh.key != row["mesh"]
            or row["clock"] != (row["register"] - tooth) % 16
            or not np.isfinite(phase)
            or abs(phase) > 0.35
        ):
            raise ValueError("Different initial orientation or cut")
        return mesh.place(
            mesh.poses(0.0, row["clock"] + phase, row["span_angstrom"], row["axial_angstrom"])
        )
