"""Read back a five-rotor export and measure every sampled pose from all of its sites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears.parts import Mesh, Rotor
from nanollm.geometry import Atoms
from nanollm.transmission import coupled


def read_text_pair(folder, z, positions, bonds):
    # Parse the exact V3000 subset emitted by flywheel_geometry.py, independently of XYZ.
    with (folder / "assembly.xyz").open() as xyz, (folder / "assembly.mol").open() as mol:
        if int(xyz.readline()) != len(z) or "angstrom" not in xyz.readline():
            raise ValueError("Bad XYZ length or units")
        for _ in range(4):
            mol.readline()
        if (
            mol.readline().strip() != "M  V30 BEGIN CTAB"
            or mol.readline().split()
            != ["M", "V30", "COUNTS", str(len(z)), str(len(bonds)), "0", "0", "0"]
            or mol.readline().strip() != "M  V30 BEGIN ATOM"
        ):
            raise ValueError("Bad V3000 header")
        values = np.empty_like(positions)
        for i, number in enumerate(z):
            fields = xyz.readline().split()
            if (
                len(fields) != 4
                or {"C": 6, "H": 1}[fields[0]] != number
                or mol.readline().split() != ["M", "V30", str(i + 1), *fields, "0"]
            ):
                raise ValueError("Different atom records")
            values[i] = fields[1:]
        if (
            xyz.read()
            or not np.allclose(values, positions, rtol=0, atol=6e-11)
            or mol.readline().strip() != "M  V30 END ATOM"
            or mol.readline().strip() != "M  V30 BEGIN BOND"
        ):
            raise ValueError("Inconsistent geometry")
        for i, (u, v) in enumerate(bonds, 1):
            if mol.readline().split() != ["M", "V30", str(i), "1", str(u + 1), str(v + 1)]:
                raise ValueError("Incorrect bond")
        if mol.read().splitlines() != ["M  V30 END BOND", "M  V30 END CTAB", "M  END"]:
            raise ValueError("Incomplete structure")
    return float(np.max(np.abs(values - positions)))


def audit(folder):
    record = folder / "result.json"
    data = json.loads(record.read_bytes())
    for name in ("geometry.npz", "motion.npz", "assembly.xyz", "assembly.mol", "CREDITS.txt"):
        if data["files"][name] != digest(folder / name):
            raise ValueError(f"Different {name}")
    with np.load(folder / "geometry.npz", allow_pickle=False) as g:
        z = g["numbers"]
        coords = g["body_angstrom"]
        edges = g["edges"]
        groups = g["rotor"]
        shaft = g["shaft"]
    if (
        len(z) != data["atoms"]
        or coords.shape != (len(z), 3)
        or edges.shape != (data["bonds"], 2)
        or not np.array_equal(groups, np.repeat(np.arange(5), data["counts"]))
        or not np.array_equal(shaft, groups >= 3)
        or edges.min() < 0
        or edges.max() >= len(z)
        or np.any(groups[edges[:, 0]] != groups[edges[:, 1]])
    ):
        raise ValueError("Coordinates, subassemblies or connectivity changed")
    with np.load(folder / "motion.npz", allow_pickle=False) as m:
        sample = m["samples"]
        steps = m["steps"]
        poses = m["poses"]
        peak = max(float(m["driver_nn"].max()), float(m["output_nn"].max()))
        if tuple(m["columns"].tolist()) != coupled.COLUMNS:
            raise ValueError("Unexpected motion columns")
    run = data["run"]
    if (
        len(steps) != data["samples"]
        or steps[0] != 0
        or steps[-1] != run["steps"]
        or np.any(np.diff(steps) <= 0)
        or not np.allclose(sample[:, 0], steps * run["dt_ps"], rtol=0, atol=1e-9)
        or not np.allclose(sample[:, 1:3], poses[:, :2], rtol=0, atol=1e-13)
        or not np.allclose(run["span_angstrom"] + sample[:, 14], poses[:, 2], rtol=0, atol=1e-13)
        or not np.all(poses[:, 3] == run["axial_angstrom"])
        or abs(peak - run["peak_reaction_nn"]) > 1e-10
        or abs(float(sample[:, 12].min()) - run["min_r_over_sigma"]) > 1e-10
        or abs(float(np.max(np.abs(sample[:, 13]))) - run["peak_phase_teeth"]) > 1e-10
        or abs(float(sample[-1, 5]) - run["load_work_ev"]) > 1e-10
    ):
        raise ValueError("Sampled motion disagrees with trajectory metrics")
    n = int(np.sum(shaft == 0))
    mesh = Mesh(
        Rotor("input", 8, Atoms(z[:n], coords[:n]), edges[edges[:, 0] < n], "stored"),
        Rotor("output", 32, Atoms(z[n:], coords[n:]), edges[edges[:, 0] >= n] - n, "stored"),
    )
    placed = np.vstack([a.xyz for a in mesh.place(poses[0])])
    error = read_text_pair(folder, z, placed, edges)
    print(data["case"], len(z), "atoms", len(edges), "bonds verified", flush=True)
    largest = np.zeros(7)
    for start in range(0, len(steps), 32):
        ix = slice(start, start + 32)
        # No reuse of cached neighbors or exclusion of the flywheel.
        direct = mesh.contacts(poses[ix], scale=run["request"]["scale"])[:, [0, 1, 2, 3, 4, 5, 7]]
        archived = sample[ix, 6:13]
        if not np.allclose(direct, archived, rtol=1e-8, atol=1e-9):
            raise ValueError(f"Full contact mismatch near sample {start}")
        largest = np.maximum(largest, np.max(np.abs(direct - archived), axis=0))
        if start % 512 == 0:
            print(data["case"], start, "of", len(steps), flush=True)
    return dict(
        snapshot=data["snapshot"],
        case=data["case"],
        result_sha256=digest(record),
        atoms=len(z),
        bonds=len(edges),
        counts=data["counts"],
        samples=len(steps),
        max_xyz_error_angstrom=error,
        contact_errors=dict(zip(coupled.COLUMNS[6:13], largest.tolist(), strict=True)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.folder.resolve()):
        p.error("Write the audit outside the example")
    result = audit(a.folder)
    atomic_json(a.out, result)
    print(result)
