"""One-dimensional energy and force checks at close bushing contacts."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from nanollm.geometry import Atoms
from nanollm.lammps import initialization, tables, write_data

# Use several difference lengths to expose sensitivity to branch changes.
SCALE = (0.01, 0.001, 0.0001, 0.00001)
RCMIN_CH = 1.3


def distances(r):
    if not 1 < r < 1.8:
        raise ValueError("Expected a short H–C contact in Å")
    return sorted(
        {base + sign * step for base in (r, RCMIN_CH) for step in (0.0, *SCALE) for sign in (-1, 1)}
    )


def script(split, index, unit, offsets):
    if index < 1 or np.shape(unit) != (3,) or not np.isclose(np.linalg.norm(unit), 1):
        raise ValueError("Invalid probe atom or direction")
    if not len(offsets) or not np.isfinite(offsets).all() or np.max(np.abs(offsets)) > 0.53:
        raise ValueError("Unsafe force sweep")
    code = (
        initialization(split)
        + f"""
group probe id {index}
variable px equal fcm(probe,x)
variable py equal fcm(probe,y)
variable pz equal fcm(probe,z)
thermo 1
thermo_style custom step pe v_px v_py v_pz
thermo_modify norm no format float %.16g
"""
    )
    previous = 0.0
    for offset in offsets:
        a, b, c = unit * (offset - previous)
        code += f"displace_atoms probe move {a:.16g} {b:.16g} {c:.16g} units box\nrun 0 post no\n"
        previous = offset
    return code


def gradients(records, center):
    def at(radius):
        return records[radius]

    middle = at(center)
    estimates = []
    for h in SCALE:
        left = at(center - h)
        right = at(center + h)
        finite_difference = (left["energy"] - right["energy"]) / (2 * h)
        estimates.append(
            dict(
                step_angstrom=h,
                negative_central_derivative_ev_a=finite_difference,
                force_error_ev_a=middle["force"] - finite_difference,
                left_force_ev_a=left["force"],
                right_force_ev_a=right["force"],
                left_delta_ev=left["energy"] - middle["energy"],
                right_delta_ev=right["energy"] - middle["energy"],
            )
        )
    return dict(distance_angstrom=center, force_ev_a=middle["force"], checks=estimates)


def measure(sim, frame, split, h_id, c_id):
    n = len(frame)
    if (
        sim.field != "airebo"
        or not 0 < split < n
        or frame.shape != (n, 8)
        or not np.array_equal(frame[:, 0], np.arange(1, n + 1))
        or not np.isfinite(frame).all()
        or not np.isin(frame[:, 1], [1, 2]).all()
        or not 1 <= h_id <= n
        or not 1 <= c_id <= n
        or frame[h_id - 1, 1] != 2
        or frame[c_id - 1, 1] != 1
        or (h_id <= split) != (c_id <= split)
    ):
        raise ValueError("Invalid contact or restart")
    pos = frame[:, 2:5]
    delta = pos[h_id - 1] - pos[c_id - 1]
    r = float(np.linalg.norm(delta))
    rr = distances(r)
    unit = delta / r
    types = np.where(frame[:, 1] == 1, 6, 1)
    parts = tuple(Atoms(types[s], pos[s]) for s in (slice(split), slice(split, None)))
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        write_data(folder, parts)
        out = sim.run(folder, script(split, h_id, unit, np.asarray(rr) - r))
    values = tables(out)
    if len(values) != len(rr) or any(v.shape != (1, 5) for v in values):
        raise ValueError("Unexpected probe length")
    records = {
        q: dict(energy=float(row[0, 1]), force=float(row[0, 2:] @ unit))
        for q, row in zip(rr, values, strict=True)
    }
    if not np.isclose(records[r]["force"], frame[h_id - 1, 5:] @ unit, atol=1e-5, rtol=1e-6):
        raise ValueError("Restart does not reproduce the saved projected force")
    return dict(
        h_id=h_id, c_id=c_id, as_found=gradients(records, r), at_switch=gradients(records, RCMIN_CH)
    )
