"""Restart a finite FIRE relaxation and assess residuals with a second minimizer."""

import re
import tempfile
from pathlib import Path

import numpy as np

from nanollm.geometry import Atoms
from nanollm.lammps import tables, write_data

from .compliance import observe, template


def restart_script(n, clamps, steps, target):
    base = template(n, clamps, steps, target)
    if base.count("min_style fire") != 1 or base.count("dmax 0.05") != 1:
        raise ValueError("Changed FIRE template")
    return (
        base.replace("min_style fire", "min_style cg")
        .replace("min_modify dmax 0.05", "min_modify dmax 0.05 line quadratic")
        .replace(f" {steps} {steps}\n", f" {steps} {steps * 10}\n")
    )


def tail_forces(frame, clamps, split):
    force = np.linalg.norm(frame[:, 5:8], axis=1)
    ids = np.where(~clamps)[0]
    largest = ids[force[ids].argsort()[::-1][:5]]
    return dict(
        mobile_force_quantiles_ev_a=np.quantile(force[ids], [0.5, 0.95, 0.99, 1.0]).tolist(),
        largest=[
            dict(
                id=int(i + 1),
                rotor="driver" if i < split else "follower",
                species="C" if frame[i, 1] == 1 else "H",
                force_ev_a=float(force[i]),
                xyz=frame[i, 2:5].tolist(),
            )
            for i in largest
        ],
    )


def refine(sim, beam, pose, clamps, frame, *, steps, target):
    if sim.field != "airebo":
        raise ValueError("Expected AIREBO")
    source = beam.mesh.place(pose)
    pos = np.concatenate([a.xyz for a in source])
    types = np.concatenate([a.numbers for a in source])
    n = len(source[0])
    span = pose[2]
    observe(frame, types, n, span)
    if np.max(np.abs(pos[clamps] - frame[clamps, 2:5])) > 1e-8:
        raise ValueError("Drifting supports")
    start = tuple(Atoms(types[idx], frame[idx, 2:5]) for idx in (slice(n), slice(n, None)))
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_data(root, start)
        log = sim.run(root, restart_script(n, clamps, steps, target), timeout=7200)
        before, after = [
            np.loadtxt(root / name, skiprows=9) for name in ("before.dump", "after.dump")
        ]
    first, middle, last = (a[-1] for a in tables(log))
    if not np.allclose(before, frame, rtol=1e-6, atol=1e-6):
        raise ValueError("Restart did not reproduce initial forces")
    if np.max(np.abs(after[clamps, 2:5] - pos[clamps])) > 1e-8 or last[1] > first[1] + 1e-5:
        raise ValueError("Supports moved or total potential increased")
    residual = np.linalg.norm(after[~clamps, 5:])
    match = re.search(r"Stopping criterion = (.+)", log)
    motion = np.linalg.norm(after[~clamps, 2:5] - frame[~clamps, 2:5], axis=1)
    return (
        dict(
            reason=match[1].strip() if match else "unknown",
            iterations=int(middle[0]),
            residual_fnorm_ev_a=float(residual),
            target_fnorm_ev_a=target,
            converged=bool(residual <= target),
            energy_drop_ev=float(first[1] - last[1]),
            added_rms_change_angstrom=float(np.mean(motion**2) ** 0.5),
            before=observe(before, types, n, span) | tail_forces(before, clamps, n),
            after=observe(after, types, n, span) | tail_forces(after, clamps, n),
        ),
        after,
        log,
    )
