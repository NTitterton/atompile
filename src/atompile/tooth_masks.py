"""Reconstruct a Two Drives rotor from two public rows with NumPy.

All site indices in removed and caps refer to the *original* graph. Only
after placing hydrogen caps do we need to renumber the remaining sites.
"""

from __future__ import annotations

import math

import numpy as np


def indices(items, width, n):
    """Check before indexing. In particular, never accept negative wraparound."""
    x = np.asarray(items)
    if x.shape == (0,):
        return np.empty((0, width), dtype=np.int64)
    if (
        x.ndim != 2
        or x.shape[1] != width
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or x.max() >= n
    ):
        raise ValueError("Invalid source atom indices")
    return x.astype(np.int64)


def rebuild(rotor, cut):
    """Return atomic numbers, coordinates in Å and zero-based single bonds in table order."""
    if (
        rotor["rotor"] != cut["rotor"]
        or cut["rejected"] is not None
        or type(cut["mask"]) is not int
        or cut["mask"] != cut["canonical"]
        or not 0 <= cut["mask"] < 1024
        or cut["cap_length_angstrom"] != 1.095
    ):
        raise ValueError("Select one canonical mask and its original rotor")
    numbers = np.asarray(rotor["atomic_numbers"])
    xyz = np.asarray(rotor["positions_angstrom"], dtype=np.float64)
    n = len(numbers)
    if (
        not n
        or numbers.shape != (n,)
        or numbers.dtype.kind not in "iu"
        or not np.isin(numbers, [1, 6]).all()
        or xyz.shape != (n, 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Invalid original geometry")
    edges = indices(rotor["bond_index"], 2, n)
    if (
        not len(edges)
        or np.any(edges[:, 0] == edges[:, 1])
        or len(np.unique(np.sort(edges, axis=1), axis=0)) != len(edges)
    ):
        raise ValueError("Invalid original bonds")
    removed = indices([[i] for i in cut["removed"]], 1, n).ravel()
    if np.any(np.diff(removed) <= 0):
        raise ValueError("Expected unique source IDs in ascending order")
    keep = np.ones(n, dtype=bool)
    keep[removed] = False
    caps = indices(cut["caps"], 2, n)
    parent, lost = caps.T
    # Reconstruct the full list of cut bonds independently of the cap list.
    crossing = edges[keep[edges[:, 0]] != keep[edges[:, 1]]]
    crossing = np.where(keep[crossing[:, 0], None], crossing, crossing[:, ::-1])
    expected = crossing[np.lexsort((crossing[:, 1], crossing[:, 0]))]
    if (
        not np.array_equal(expected, caps)
        or np.any(numbers[caps] != 6)
        or len(np.unique(lost)) != len(caps)
    ):
        raise ValueError("Caps do not account for each exposed carbon bond")
    vectors = xyz[lost] - xyz[parent]
    distance = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(distance).all() or np.any(distance == 0):
        raise ValueError("Invalid cap direction")
    caps_xyz = xyz[parent] + cut["cap_length_angstrom"] * vectors / distance
    result_xyz = np.concatenate([xyz[keep], caps_xyz])
    result_z = np.concatenate([numbers[keep].astype(np.int8), np.ones(len(parent), dtype=np.int8)])
    new_ids = np.cumsum(keep) - 1
    unchanged = new_ids[edges[keep[edges].all(axis=1)]]
    added = np.column_stack([new_ids[parent], np.arange(keep.sum(), len(result_z))])
    bonds = np.concatenate([unchanged, added])
    degree = np.bincount(edges.ravel(), minlength=n)
    now = np.bincount(bonds.ravel(), minlength=len(result_z))
    if (
        len(result_z) != cut["atoms"]
        or len(bonds) != cut["bonds"]
        or int((result_z == 6).sum()) != cut["carbons"]
        or int((result_z == 1).sum()) != cut["hydrogens"]
        or not np.array_equal(now[: keep.sum()], degree[keep])
        or np.any(now[keep.sum() :] != 1)
    ):
        raise ValueError("Atom counts, bond counts or valences changed")
    r2 = (result_xyz[:, :2] ** 2).sum(axis=1)
    inertia = float((np.where(result_z == 1, 1.008, 12.011) * r2).sum())
    if not math.isclose(inertia, cut["inertia_amu_a2"], rel_tol=1e-10) or not math.isclose(
        float(np.sqrt(r2.max())), cut["radius_angstrom"], rel_tol=1e-10
    ):
        raise ValueError("Different inertia or radius")
    return result_z, result_xyz, bonds
