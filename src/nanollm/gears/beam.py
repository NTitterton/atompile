"""Recover the two intact rotating subassemblies from Moore's gears-on-a-beam CAD."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from nanollm.geometry import Atoms
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from .parts import REFERENCE, Mesh, Rotor, cad, rotate

ASSEMBLY = "Diamondback Blocks/assemblies/clip in gears/gears_on_beam.mmp"


def member_indices(record, anchor):
    chunks = np.asarray(record["chunk"])
    edges = np.asarray(record["bond_index"])
    a, b = chunks[edges].T
    active = {record["chunk_names"].index(anchor)}
    for _ in range(len(record["chunk_names"])):
        old = len(active)
        left, right = list(active), list(active)
        active.update(a[np.isin(b, right)].tolist())
        active.update(b[np.isin(a, left)].tolist())
        if len(active) == old:
            break
    selection = np.flatnonzero(np.isin(chunks, list(active)))
    if len(active) != 3:
        raise ValueError("Expected the rim and its two covalently bonded bushings")
    return selection


def undirected(edges):
    return {tuple(map(int, p)) for p in np.sort(edges, axis=1)}


@dataclass(frozen=True)
class Matched:
    rotor: Rotor
    center: np.ndarray
    angle: float
    indices: np.ndarray
    stats: dict


def align(record, anchor, source):
    indices = member_indices(record, anchor)
    if len(indices) != len(source.atoms):
        raise ValueError("Different rotor size")
    x = np.asarray(record["positions_angstrom"])[indices]
    z = np.asarray(record["atomic_numbers"], dtype=np.int8)[indices]
    center = x.mean(0)
    rel = x - center
    radius = np.linalg.norm(rel[:, :2], axis=1)
    rim = radius >= np.quantile(radius, 0.9)
    center[2] = x[rim, 2].mean()
    rel = x - center
    phase = np.angle(np.mean(np.exp(1j * source.teeth * np.arctan2(rel[rim, 1], rel[rim, 0]))))
    # Test every tooth offset using positions and element identity. Distinct
    # orientations of the same nominal tooth count can have different hubs.
    tree = cKDTree(np.c_[source.atoms.xyz, source.atoms.numbers * 5.0])
    choices = []
    for k in range(source.teeth):
        angle = phase / source.teeth + k * source.period
        local = rotate(rel, -angle)
        distance, ids = tree.query(np.c_[local, z * 5.0])
        choices.append((float(np.mean(distance**2) ** 0.5), float(distance.max()), k, angle, ids))
    choices.sort(key=lambda t: t[0])
    rms, maximum, k, angle, ids = choices[0]
    if (
        maximum > 0.1
        or np.unique(ids).size != len(z)
        or not np.array_equal(source.atoms.numbers[ids], z)
        or choices[1][0] < 5 * rms
    ):
        raise ValueError("Ambiguous or incomplete atom correspondence")
    order = np.argsort(ids)
    index = indices[order]
    lookup = np.full(len(record["atomic_numbers"]), -1, dtype=np.int64)
    lookup[index] = np.arange(len(index))
    edges = lookup[np.asarray(record["bond_index"])]
    if ((edges[:, 0] >= 0) != (edges[:, 1] >= 0)).any():
        raise ValueError("Separating this rotor would break a bond")
    bonds = edges[edges[:, 0] >= 0]
    if undirected(bonds) != undirected(source.bonds) or len(bonds) != len(source.bonds):
        raise ValueError("Assembly and library bond graphs differ")
    # Keep every as-drawn coordinate. The standalone geometry is used only to
    # resolve the frame and index the atoms, never as a geometric replacement.
    actual = Atoms(z[order], rotate(rel[order], -angle))
    rotor = Rotor(source.key, source.teeth, actual, bonds, record["id"])
    return Matched(
        rotor,
        center,
        angle,
        index,
        dict(
            part=source.key,
            anchor=anchor,
            atoms=len(order),
            bonds=len(bonds),
            center_angstrom=center.tolist(),
            orientation_rad=float(angle),
            tooth_index=k,
            rms_difference_angstrom=rms,
            largest_difference_angstrom=maximum,
            second_orientation_rms_angstrom=choices[1][0],
        ),
    )


def reorient(rotor, angle):
    atoms = Atoms(rotor.atoms.numbers, rotate(rotor.atoms.xyz, angle))
    return Rotor(rotor.key, rotor.teeth, atoms, rotor.bonds, rotor.origin)


@dataclass(frozen=True)
class Beam:
    mesh: Mesh
    span: float
    axial: float
    clock: float
    driver_ids: np.ndarray
    follower_ids: np.ndarray
    report: dict

    def pose(self):
        return self.mesh.poses(0, self.clock, self.span, self.axial)

    def contact(self):
        q = self.mesh.contacts(self.pose())
        return dict(
            interaction_ev=float(q[0]),
            reaction_nn=float(np.linalg.norm(q[1:4]) * EV_PER_ANGSTROM_TO_NN),
            driver_pn_nm=float(q[4] * EV_TO_PN_NM),
            follower_pn_nm=float(q[5] * EV_TO_PN_NM),
            distance_angstrom=float(q[6]),
            min_r_over_sigma=float(q[7]),
        )


def recover(reference=REFERENCE):
    file = pq.ParquetFile(reference)
    index = file.read(columns=["source_path"])["source_path"].to_pylist().index(ASSEMBLY)
    record = file.read_row_group(index).to_pylist()[0]
    if record["source_path"] != ASSEMBLY or record["n_placeholders"] != 0:
        raise ValueError("Unexpected CAD assembly")
    a = align(record, "bevel gear 1", cad("S8", reference))
    b = align(record, "16 TOOTH SPUR GEAR", cad("S16", reference))
    vector = b.center - a.center
    distance = float(np.linalg.norm(vector[:2]))
    axial = float(vector[2])
    axis_angle = math.atan2(vector[1], vector[0])
    driver_angle = a.angle - axis_angle
    turn = driver_angle / a.rotor.period
    # Rebase the zero of the driver to its actual assembly phase. The follower
    # moves by minus that many pitches, leaving its tooth register as a variable.
    mesh = Mesh(reorient(a.rotor, driver_angle), reorient(b.rotor, -turn * b.rotor.period))
    clock = float(((b.angle - axis_angle - math.pi) / b.rotor.period - 0.5 + turn) % b.rotor.teeth)
    pose = mesh.poses(0, clock, distance, axial)
    fitted = np.vstack([part.xyz for part in mesh.place(pose)])
    ids = np.r_[a.indices, b.indices]
    original = np.asarray(record["positions_angstrom"])[ids]
    delta = rotate(fitted, axis_angle) + a.center - original
    maximum = float(np.linalg.norm(delta, axis=-1).max())
    if maximum > 1e-8 or np.unique(ids).size != len(ids):
        raise ValueError("Failed to recover intact CAD coordinates")
    info = dict(
        source_path=ASSEMBLY,
        source_sha256=record["source_sha256"],
        assembly_atoms=record["n_atoms"],
        active_atoms=len(ids),
        driver=a.stats,
        follower=b.stats,
        span_angstrom=distance,
        axial_angstrom=axial,
        clock_teeth=clock,
        initial_turn_teeth=float(turn),
        axes_direction_rad=axis_angle,
        max_reconstruction_error_angstrom=maximum,
    )
    return Beam(mesh, distance, axial, clock, a.indices, b.indices, info)
