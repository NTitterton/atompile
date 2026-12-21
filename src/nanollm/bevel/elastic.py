"""Check whether the mesh reaction at a fixed shaft angle survives internal relaxation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from nanollm import reference
from nanollm.gears import stationary
from nanollm.geometry import Atoms
from nanollm.lammps import Simulator

from . import dynamics as d
from . import geometry

# Entries correspond to CC, CH and HH in the pinned CH.airebo file.
REBO = np.array([2.0, 1.8, 1.7])
SIGMA = np.array([3.4, 3.025, 2.65])
EPS4 = 4 * np.array([0.002843732471143, 0.002064935027177, 0.001499422575693])
PAIRS = {"mesh": (2, 3), "drive": (1, 2), "output": (0, 3)}


@lru_cache
def restraints(mode):
    if mode not in ("anchors", "tubes"):
        raise ValueError("Unknown bearing support")
    b = geometry.assembly()
    anchors, motor = reference.parse_mmp(geometry.raw(), geometry.PATH)["set_indices"]
    fixed = np.zeros(len(b.xyz), bool)
    fixed[anchors] = True
    if fixed.sum() != 112 or any(fixed[p.tube_ids].sum() != 56 for p in (b.drive, b.output)):
        raise ValueError("Different nanotube restraints")
    if mode == "tubes":
        fixed[b.chunks < 2] = True
    for sign, p in ((1, b.drive), (-1, b.output)):
        ids = p.gear_ids
        along = (b.xyz[ids] - p.center) @ p.axis
        ends = ids[sign * along > 10.0]
        if len(ends) != 435 or (sign == 1 and set(ends) != set(motor)):
            raise ValueError("Different shaft end")
        fixed[ends] = True
    fixed.setflags(write=False)
    return fixed


def check_xyz(x):
    body = geometry.assembly()
    if x.shape != body.xyz.shape or not np.isfinite(x).all():
        raise ValueError("Expected one complete assembly")


def parts(x):
    """Preserve the original site order. The LAMMPS pair style acts on all four pieces."""
    b = geometry.assembly()
    check_xyz(x)
    if not np.array_equal(b.chunks < 2, np.arange(len(x)) < 504):
        raise ValueError("Different component order")
    return tuple(Atoms(b.numbers[q], x[q]) for q in (slice(504), slice(504, None)))


def graph(x):
    """Record neighbors within each REBO cutoff, including pre-existing H-H pairs."""
    b = geometry.assembly()
    check_xyz(x)
    i, j = cKDTree(x).query_pairs(2.0, output_type="ndarray").T
    h = np.asarray(b.numbers == 1, np.int8)
    r = np.linalg.norm(x[i] - x[j], axis=1)
    live = r < REBO[h[i] + h[j]]
    n = len(x)
    close = i[live] * n + j[live]
    u, v = np.sort(b.bonds.astype(np.int64), axis=1).T
    old = u * n + v
    extra = np.setdiff1d(close, old)
    missing = np.setdiff1d(old, close)
    dist = np.linalg.norm(x[u] - x[v], axis=1)
    kind = h[extra // n] + h[extra % n]
    sep = np.linalg.norm(x[extra // n] - x[extra % n], axis=1)
    return dict(
        closest_extra=[
            float(sep[kind == k].min()) if np.any(kind == k) else None for k in range(3)
        ],
        inner_extra=int((sep < np.array([1.7, 1.3, 1.1])[kind]).sum()),
        min_bond=float(dist.min()),
        max_bond=float(dist.max()),
        extra_hh=int(((h[extra // n] + h[extra % n]) == 2).sum()),
        extra_other=int(((h[extra // n] + h[extra % n]) != 2).sum()),
        lost=int(len(missing)),
        inter_piece=int((b.chunks[i[live]] != b.chunks[j[live]]).sum()),
    )


def interface(x, i, j, trees):
    """Sum the bare switched LJ forces on the second body, an independent check."""
    b = geometry.assembly()
    u, v = trees[i], trees[j]
    pairs = u.sparse_distance_matrix(v, geometry.LIMIT + 1.0e-6, output_type="ndarray")
    if not len(pairs):
        raise ValueError("Unexpectedly separated pieces")
    a = np.flatnonzero(b.chunks == i)[pairs["i"]]
    z = np.flatnonzero(b.chunks == j)[pairs["j"]]
    k = np.asarray(b.numbers[a] == 1, np.int8) + (b.numbers[z] == 1)
    r = pairs["v"]
    s = SIGMA[k]
    ratio = r / s
    # For excluded overlaps the check is just a diagnostic number.
    safe = np.maximum(0.5, r)
    t = np.clip((safe / s - 2.16) / 0.84, 0.0, 1.0)
    p = (s / safe) ** 6
    coeff = (
        EPS4[k]
        * p
        * (
            (1.0 - t) ** 2 * (1.0 + 2 * t) * 6 * (2 * p - 1) / safe
            + (p - 1) * 6 * t * (1 - t) / (0.84 * s)
        )
        / safe
    )
    vector = (x[z] - x[a]).T @ coeff * d.NN
    return dict(nearest=float(r.min()), ratio=float(ratio.min()), lj_nn=vector.tolist())


def inspect(x, minimum):
    """The output tube and gear must be isolated from the opposite tube."""
    b = geometry.assembly()
    if not 0.0 < minimum <= 1.0:
        raise ValueError("Expected a reduced distance")
    edges = graph(x)
    trees = [cKDTree(x[b.chunks == k]) for k in range(4)]
    gaps = min(
        float(trees[j].query(trees[i].data, k=1)[0].min()) for i, j in ((0, 1), (0, 2), (1, 3))
    )
    links = {name: interface(x, i, j, trees) for name, (i, j) in PAIRS.items()}
    failures = []
    if gaps <= geometry.LIMIT:
        failures.append("unexpected_interface")
    if edges["lost"]:
        failures.append("lost_edge")
    if edges["inter_piece"]:
        failures.append("rebo_contact")
    if any(q["ratio"] < minimum for q in links.values()):
        failures.append("overlap")
    return dict(edges=edges, opposite_gap=gaps, links=links, excluded=failures)


def reaction(x, force, design, contacts):
    """Forces on output pair and tubes cancel all their internal contributions."""
    b = geometry.assembly()
    check_xyz(force)
    f = force * d.NN
    sums = np.stack([f[b.chunks == i].sum(axis=0) for i in range(4)])
    mesh = sums[0] + sums[3]
    check = {
        name: float(np.linalg.norm(vector - contacts["links"][name]["lj_nn"]))
        for name, vector in (("mesh", mesh), ("drive", -sums[1]), ("output", -sums[0]))
    }
    torques = []
    for p, offset in zip((b.drive, b.output), b.offsets(design.mount), strict=True):
        ids = p.gear_ids
        moment = np.cross(x[ids] - p.center - offset, force[ids]).sum(axis=0)
        torques.append(float((moment @ p.axis) * d.TORQUE))
    return dict(
        mesh_nn=float(np.linalg.norm(mesh)),
        mesh_vector=mesh.tolist(),
        piece_nn=np.linalg.norm(sums, axis=1).tolist(),
        imbalance_nn=float(np.linalg.norm(sums.sum(axis=0))),
        lj_error_nn=check,
        torque_pn_nm=torques,
    )


def distortion(x, y, design):
    """Signed least-squares change of rim angle after removing mean translation."""
    b = geometry.assembly()
    rims = []
    for p, offset in zip((b.drive, b.output), b.offsets(design.mount), strict=True):
        radius = np.linalg.norm(p.gear[:, 3:6], axis=1)
        ids = p.gear_ids[radius >= np.quantile(radius, 0.90)]
        axis = p.axis
        a = x[ids] - p.center - offset
        z = y[ids] - p.center - offset
        shift = z.mean(0) - a.mean(0)
        a -= a.mean(0)
        z -= z.mean(0)
        a -= np.outer(a @ axis, axis)
        z -= np.outer(z @ axis, axis)
        theta = np.arctan2(np.cross(a, z).sum(0) @ axis, (a * z).sum())
        rims.append(dict(angle_rad=float(theta), shift=shift.tolist()))
    return dict(rims=rims, max_angstrom=float(np.linalg.norm(x - y, axis=1).max()))


def reload(sim, x, version):
    with stationary.forces(sim, parts(x)) as engine:
        if engine.version != version:
            raise ValueError("Unexpected LAMMPS revision")
        return engine.compute(x)


def solve(x, mode, settings):
    """Minimize with the archive's pinned field and verify with a fresh force call."""
    b = geometry.assembly()
    mask = restraints(mode)
    sim = Simulator.local()
    sol = settings["solver"]
    version = settings["version_lammps"]
    change = stationary.Transform(stationary.springs(x, b.bonds, [], mask))
    with stationary.forces(sim, parts(x)) as engine:
        if engine.version != version:
            raise ValueError("Unexpected LAMMPS revision")
        measured = engine.compute(x)
        info, y, f, hist = stationary.solve(
            engine.compute,
            x,
            mask,
            change,
            target=sol["force_norm_ev_per_angstrom"],
            limit=sol["max_iterations"],
        )
    energy, forces = reload(sim, y, version)
    check = dict(
        energy_error_ev=abs(float(energy) - float(hist[:, 0].min())),
        force_error_ev_a=float(np.max(np.abs(forces - f))),
    )
    return dict(
        energy_ev=float(measured[0]), final_ev=float(energy), solver=info, repeat=check
    ), dict(start=x, force=measured[1], relaxed=y, final_force=f, history=hist)
