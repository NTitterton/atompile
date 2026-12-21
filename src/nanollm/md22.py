"""Independent DWNT benchmark using every frame of Chmiela et al.'s MD22 trajectory."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from atompile.catalog import Catalog
from atompile.fetch import atomic_json, check_receipt, digest

from .geometry import Atoms
from .lammps import Simulator, initialization, tables, write_data
from .mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

URL = "https://sgdml.org/secure_proxy.php?file=repo/datasets/md22_double-walled_nanotube.npz"
SHA = "8695d9505da709f125b6e7eb38377ff9debf490eb0fb80ad93bbf0620451ceff"
KCAL_MOL_EV = 4184.0 / (6.02214076e23 * 1.602176634e-19)
FIELDS = ("airebo", "kc", "ilp")


def reference(original: Path, raw: Path):
    """Check the public colabfit conversion, then use the highest precision geometry."""
    if digest(original) != SHA:
        raise ValueError("Wrong MD22 NPZ checksum")
    with np.load(original, allow_pickle=False) as f:
        if str(f["r_unit"]) != "Ang" or str(f["e_unit"]) != "kcal/mol":
            raise ValueError("Unexpected MD22 units")
        xyz, z, energy, forces = f["R"], f["z"], f["E"].ravel() * KCAL_MOL_EV, f["F"] * KCAL_MOL_EV
        theory = str(f["theory"])
    shard = next(Catalog.load().select(["md22-tube"]))
    path = shard.local(raw)
    check_receipt(shard, path, rehash=True)
    data = pq.read_table(
        path, columns=["names", "atomic_numbers", "energy", "positions", "atomic_forces"]
    )
    order = np.array([int(v[0].split("_")[-1]) for v in data["names"].to_pylist()])
    if not np.array_equal(np.sort(order), np.arange(len(xyz))):
        raise ValueError("Not a permutation of the MD22 trajectory")
    if (pc.list_flatten(data["atomic_numbers"]).to_numpy().reshape(-1, len(z)) != z).any():
        raise ValueError("Mismatch in trajectory atom order")

    def vectors(name):
        return pc.list_flatten(pc.list_flatten(data[name])).to_numpy().reshape(xyz.shape)

    delta = data["energy"].to_numpy() - energy[order]
    match = {
        "max_abs_position_difference_angstrom": float(abs(vectors("positions") - xyz[order]).max()),
        "max_abs_force_difference_ev_a": float(abs(vectors("atomic_forces") - forces[order]).max()),
        "mean_energy_offset_ev": float(delta.mean()),
        "max_abs_centered_energy_difference_ev": float(abs(delta - delta.mean()).max()),
    }
    if (
        match["max_abs_position_difference_angstrom"] > 5.1e-5
        or match["max_abs_force_difference_ev_a"] > 2.5e-5
        or match["max_abs_centered_energy_difference_ev"] > 1e-4
    ):
        raise ValueError(f"Inconsistent copies: {match}")
    if not all(np.isfinite(x).all() for x in (xyz, forces, energy)):
        raise ValueError("Non-finite MD22 labels")
    return (
        xyz,
        z,
        energy,
        forces,
        {"theory": theory, "colabfit_check": match, "source": URL, "sha256": SHA},
    )


def walls(xyz):
    """Assign walls by connected components of the first frame within 1.80 Å."""
    tree = cKDTree(xyz)
    n, component = connected_components(tree.sparse_distance_matrix(tree, 1.8))
    if n != 2:
        raise ValueError("Expected exactly two tube walls")
    # The inner wall is the long, narrow component.
    axes = [np.linalg.eigvalsh(np.cov(xyz[component == i].T)) for i in range(n)]
    return component == np.argmax([a[-1] / a[0] for a in axes])


def shaft_axis(xyz, mask):
    x = xyz[:, mask] - xyz[:, mask].mean(axis=1, keepdims=True)
    axes = np.linalg.eigh(np.einsum("fij,fik->fjk", x, x))[1][:, :, -1]
    axes[axes[:, 2] < 0] *= -1
    return axes


def observables(xyz, z, mask, forces):
    """Project net shaft force and torque about the instantaneous mass center."""
    mass = np.where(z[mask] == 6, 12.011, 1.008)
    p = xyz[:, mask]
    cm = np.average(p, axis=1, weights=mass)
    axis = shaft_axis(xyz, mask & (z == 6))
    f = forces[:, mask].sum(axis=1) * EV_PER_ANGSTROM_TO_NN
    t = np.cross(p - cm[:, None, :], forces[:, mask]).sum(axis=1) * EV_TO_PN_NM
    axial = np.sum(f * axis, axis=1)
    return {
        "net_force_nn": f,
        "axial_force_nn": axial,
        "lateral_force_nn": f - axis * axial[:, None],
        "axial_torque_pn_nm": np.sum(t * axis, axis=1),
    }


def replay(sim: Simulator, xyz, z, mask):
    """Evaluate each frozen frame, preserving input coordinates and atom indices."""
    order = np.r_[np.flatnonzero(mask), np.flatnonzero(~mask)]
    parts = tuple(Atoms(z[m], xyz[0, m]) for m in (mask, ~mask))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root, parts, sim.field)
        with (root / "frames.dump").open("w") as f:
            for j, frame in enumerate(xyz):
                print(f"ITEM: TIMESTEP\n{j}\nITEM: NUMBER OF ATOMS\n{len(z)}", file=f)
                print(
                    "ITEM: BOX BOUNDS ff ff ff\n-80 80\n-80 80\n-80 80\nITEM: ATOMS id x y z",
                    file=f,
                )
                for i, (x, y, h) in enumerate(frame[order], 1):
                    print(f"{i} {x:.12f} {y:.12f} {h:.12f}", file=f)
        script = (
            initialization(len(parts[0]), sim.field)
            + """thermo 1
thermo_style custom step pe
thermo_modify norm no format float %.17g
dump force all custom 1 forces.dump id fx fy fz
dump_modify force sort id format float %.13g
rerun frames.dump dump x y z box no
"""
        )
        stdout = sim.run(root, script)
        thermo = np.vstack(tables(stdout))
        if not np.array_equal(thermo[:, 0], np.arange(len(xyz))):
            raise ValueError("Rerun did not read all the requested frames")
        energies = thermo[:, 1]
        prediction = np.empty_like(xyz)
        with (root / "forces.dump").open("rb") as f:
            for i in range(len(xyz)):
                lines = [f.readline() for _ in range(9)]
                if (
                    int(lines[1]) != i
                    or int(lines[3]) != len(z)
                    or not lines[8].startswith(b"ITEM: ATOMS id fx fy fz")
                ):
                    raise ValueError("Incomplete force dump")
                rows = np.fromstring(
                    b"".join(f.readline() for _ in range(len(z))), sep=" "
                ).reshape(-1, 4)
                if not np.array_equal(rows[:, 0], np.arange(1, len(z) + 1)):
                    raise ValueError("Reordered atoms")
                prediction[i, order] = rows[:, 1:]
            if f.read(1):
                raise ValueError("Extra force dump")
        if (
            energies.shape != (len(xyz),)
            or not np.isfinite(energies).all()
            or not np.isfinite(prediction).all()
        ):
            raise ValueError(f"Invalid energy or force series ({len(energies)} energies)")
        return energies, prediction


def statistics(ref, test):
    a, b = np.ravel(ref), np.ravel(test)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("Need paired observations")
    return {
        "mae": float(abs(a - b).mean()),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
        "zero_rmse": float(np.sqrt(np.mean(a**2))),
        "pearson": float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None,
        "sign_accuracy": float(np.mean(np.sign(a) == np.sign(b))),
    }


def evaluate(original, raw, dest, report, limit=None, fields=FIELDS):
    xyz, z, energy, forces, summary = reference(original, raw)
    if limit is not None:
        if not 2 <= limit <= len(xyz):
            raise ValueError("Invalid frame limit")
        xyz, energy, forces = xyz[:limit], energy[:limit], forces[:limit]
    mask = walls(xyz[0])
    ref = observables(xyz, z, mask, forces)
    summary.update(frames=len(xyz), shaft=int(mask.sum()), sleeve=int((~mask).sum()), methods={})
    columns = {"frame": np.arange(len(xyz)), "energy_ev": energy, **ref}
    for method in fields:
        pe, force = replay(Simulator.local(method), xyz, z, mask)
        obs = observables(xyz, z, mask, force)
        cols = {key: statistics(ref[key], v) for key, v in obs.items()}
        cols["site_force_ev_a"] = statistics(forces, force)
        cols["centered_energy_ev"] = statistics(energy - energy.mean(), pe - pe.mean())
        summary["methods"][method] = cols
        columns.update({f"{method}_{k}": v for k, v in obs.items()})
        columns[f"{method}_energy_ev"] = pe
        print(method, "wall torque", cols["axial_torque_pn_nm"], flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: v.tolist() for k, v in columns.items()}), dest, compression="zstd")
    atomic_json(report, summary)
