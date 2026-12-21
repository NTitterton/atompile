"""Relax selected frames with the four physical bushings fixed in LAMMPS."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from nanollm.lammps import POTENTIAL_SHA256, initialization, tables, write_data
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from .beam import ASSEMBLY
from .parts import REFERENCE


def bushing_mask(beam, reference=REFERENCE):
    f = pq.ParquetFile(reference)
    index = f.read(columns=["source_path"])["source_path"].to_pylist().index(ASSEMBLY)
    record = f.read_row_group(index).to_pylist()[0]
    if record["source_sha256"] != beam.report["source_sha256"]:
        raise ValueError("Reference geometry mismatch")
    is_bushing = [name in ("bushing1", "bushing2") for name in record["chunk_names"]]
    active = np.r_[beam.driver_ids, beam.follower_ids]
    mask = np.asarray(is_bushing)[np.array(record["chunk"])[active]]
    if not mask.any() or mask.all():
        raise ValueError("No mobile rim or no fixed bushing")
    return mask


def template(n, clamps, maxiter, tolerance):
    if (
        not 1 <= maxiter <= 5000
        or not 1e-6 <= tolerance <= 0.1
        or n <= 0
        or clamps.ndim != 1
        or clamps.dtype != np.bool_
        or not clamps[:n].any()
        or not clamps[n:].any()
    ):
        raise ValueError("Unexpected minimization parameters")
    ids = np.flatnonzero(clamps) + 1
    groups = " &\n".join(" ".join(map(str, ids[j : j + 60])) for j in range(0, len(ids), 60))
    return (
        initialization(n)
        + f"""
thermo 50
thermo_style custom step pe fnorm fmax
thermo_modify norm no format float %.16g
run 0
write_dump all custom before.dump id type x y z fx fy fz modify sort id format float %.16g
group clamps id {groups}
fix mounting clamps setforce 0.0 0.0 0.0
min_style fire
timestep 0.00025
min_modify dmax 0.05
minimize 0 {tolerance:.12g} {maxiter} {maxiter}
unfix mounting
run 0
write_dump all custom after.dump id type x y z fx fy fz modify sort id format float %.16g
"""
    )


def observe(frame, types, split, span):
    n = len(types)
    if (
        frame.shape != (n, 8)
        or not np.array_equal(frame[:, 0], np.arange(n) + 1)
        or not np.array_equal(frame[:, 1], np.where(types == 6, 1, 2))
        or not np.isfinite(frame).all()
    ):
        raise ValueError("Unexpected atomic dump")
    pos = frame[:, 2:5]
    force = frame[:, 5:8]
    net = force[split:].sum(0)
    offset = pos[split:] - np.array([span, 0, 0])
    torque = np.cross(offset, force[split:]).sum(0)[2]
    min_distance = float("inf")
    min_ratio = float("inf")
    for za, siga in ((1, 2.65), (6, 3.4)):
        first = pos[:split][types[:split] == za]
        if not len(first):
            continue
        tree = cKDTree(first)
        for zb, sigb in ((1, 2.65), (6, 3.4)):
            second = pos[split:][types[split:] == zb]
            if not len(second):
                continue
            distance = float(tree.query(second)[0].min())
            min_distance = min(min_distance, distance)
            min_ratio = min(min_ratio, distance / (0.5 * (siga + sigb)))
    return dict(
        reaction_nn=float(np.linalg.norm(net) * EV_PER_ANGSTROM_TO_NN),
        follower_torque_pn_nm=float(torque * EV_TO_PN_NM),
        pair_force_residual_nn=float(np.linalg.norm(force.sum(0)) * EV_PER_ANGSTROM_TO_NN),
        min_distance_angstrom=min_distance,
        min_r_over_sigma=min_ratio,
    )


def relax(sim, beam, pose, clamps, *, maxiter=2000, tolerance=0.01):
    """Fix the original attachment sites, then remove force constraints for measurement."""
    if sim.field != "airebo":
        raise ValueError("Requires AIREBO")
    parts = beam.mesh.place(pose)
    split = len(parts[0])
    types = np.concatenate([p.numbers for p in parts])
    if len(clamps) != len(types):
        raise ValueError("Bad support mask")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_data(d, parts)
        out = sim.run(d, template(split, clamps, maxiter, tolerance), timeout=3600)
        thermos = tables(out)
        before, after = [
            np.loadtxt(d / (name + ".dump"), skiprows=9) for name in ("before", "after")
        ]
    if len(thermos) != 3:
        raise ValueError("Unexpected relaxation trajectory")
    initial, minimum, final = (t[-1] for t in thermos)
    diff = np.linalg.norm(before[:, 2:5] - after[:, 2:5], axis=1)
    if diff[clamps].max() > 1e-8 or final[1] > initial[1] + 1e-5:
        raise ValueError("A clamp moved or total potential increased")
    last = after[~clamps, 5:8]
    criterion = re.search(r"Stopping criterion = (.+)", out)
    summary = dict(
        fixed_bushing_atoms=int(clamps.sum()),
        mobile_atoms=int((~clamps).sum()),
        potential_sha256=POTENTIAL_SHA256,
        requested_fnorm_eV_A=tolerance,
        iteration_limit=maxiter,
        iterations=int(minimum[0]),
        reason=criterion[1].strip() if criterion else "unknown",
        residual_fnorm_ev_a=float(np.linalg.norm(last)),
        max_free_component_ev_a=float(np.abs(last).max()),
        converged=bool(np.linalg.norm(last) <= tolerance),
        energy_drop_ev=float(initial[1] - final[1]),
        mobile_rms_change_angstrom=float(np.mean(diff[~clamps] ** 2) ** 0.5),
        maximum_change_angstrom=float(diff.max()),
        before=observe(before, types, split, pose[2]),
        after=observe(after, types, split, pose[2]),
    )
    return summary, after, out
