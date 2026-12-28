"""Stream Fixed Torque as ASE structures. Check both signed rotations and the kinetic energy."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from io import StringIO
from pathlib import Path

import numpy as np
from ase import units

from atompile import fixed_motion
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.dynamics import INERTIA_CONVERSION
from nanollm.rival.drawings import Drawings

ROOT = Path("artifacts/experiments")
REPORT = Path("reports/fixed-torque-atoms.json")


def round_trip(atoms):
    """Check the extended XYZ fields without keeping another copy of each launch."""
    from ase.io import read, write

    with StringIO() as f:
        write(f, atoms, format="extxyz")
        f.seek(0)
        after = read(f, format="extxyz")
    if (
        not all(
            np.array_equal(atoms.arrays[k], after.arrays[k])
            for k in ("numbers", "site", "component")
        )
        or not all(
            atoms.info[k] == after.info[k] for k in ("id", "design", "case", "step", "time_ps")
        )
        or not np.allclose(atoms.positions, after.positions, atol=5.1e-9, rtol=0)
        or not np.allclose(atoms.get_velocities(), after.get_velocities(), atol=5.1e-9, rtol=0)
    ):
        raise ValueError("Unexpected precision loss in the extended XYZ pose")


def audit(fixed, motor, *, extxyz=False):
    bank = Drawings.open(fixed)
    left, right = bank.parts_by_cut["S8", 0], bank.parts_by_cut["H16", 59]
    n = len(left.atoms)
    numbers = np.concatenate((left.atoms.numbers, right.atoms.numbers))
    expected = np.vstack((left.bonds, right.bonds + n))
    designs = Counter()
    status = Counter()
    rows = 0
    checked = 0
    worst_energy = worst_speed = 0.0
    # ASE and the native kernel use slightly different atomic mass constants.
    ps = 1000 * units.fs
    ratio = (1 / ps**2) / INERTIA_CONVERSION
    for p, m, samples in fixed_motion.launches(motor):
        designs[m["design"]] += 1
        status[m["status"]] += 1
        centers = [
            (slice(0, n), 0.0, left.inertia, "driver"),
            (slice(n, None), m["span_angstrom"], right.inertia, "follower"),
        ]
        for (a, bonds), state in zip(
            fixed_motion.frames(bank, p, m, samples), samples, strict=True
        ):
            if (
                a.pbc.any()
                or a.calc is not None
                or not np.array_equal(a.numbers, numbers)
                or not np.array_equal(bonds, expected)
            ):
                raise ValueError("Changed topology or unexpected site labels")
            angular_energy = 0.0
            for part, center, moment, name in centers:
                xyz = a.positions[part]
                momentum = a.arrays["momenta"][part]
                spin = (
                    (np.dot(xyz[:, 0] - center, momentum[:, 1]) - np.dot(xyz[:, 1], momentum[:, 0]))
                    * ps
                    / moment
                )
                true = state[name + "_rad_ps"]
                if not math.isclose(spin, true, abs_tol=1e-11, rel_tol=1e-11):
                    raise ValueError("Wrong signed rotation")
                worst_speed = max(worst_speed, abs(float(spin) - true))
                angular_energy += 0.5 * m[name + "_inertia_ev_ps2"] * true**2
            energy = a.get_kinetic_energy()
            if not math.isclose(energy, angular_energy * ratio, abs_tol=1e-12, rel_tol=1e-11):
                raise ValueError("Kinetic energy differs from the two rigid rotations")
            if angular_energy > 0:
                worst_energy = max(worst_energy, abs(float(energy) / angular_energy - 1))
            rows += 1
            if extxyz and state["step"] in (0, m["steps"]):
                round_trip(a)
                checked += 1
        if sum(status.values()) % 192 == 0:
            print(sum(status.values()), "launches", rows, "poses", flush=True)
    if extxyz:
        print(checked, "extended XYZ endpoints written and read")
    return dict(
        fixed=fixed.sha256,
        motor=motor.sha256,
        designs=dict(designs),
        status=dict(status),
        atoms=len(numbers),
        bonds=len(expected),
        launches=sum(status.values()),
        poses=rows,
        positions=rows * len(numbers),
        velocities=rows * len(numbers),
        ase_fs=float(units.fs),
        expected_energy_ratio=ratio,
        max_relative_kinetic_difference=worst_energy,
        max_spin_error_rad_ps=worst_speed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed", type=Path, default=ROOT / "fixed-gears")
    p.add_argument("--motor", type=Path, default=ROOT / "fixed-torque")
    p.add_argument("--fixed-sha256", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--extxyz",
        action="store_true",
        help="Also write and read the endpoints of every seated launch in memory",
    )
    a = p.parse_args()
    stats = audit(
        Snapshot(a.fixed, sha256=a.fixed_sha256),
        Snapshot(a.motor, sha256=a.sha256),
        extxyz=a.extxyz,
    )
    if a.verify:
        old = json.loads(a.report.read_bytes())
        for k in ("max_relative_kinetic_difference", "max_spin_error_rad_ps"):
            if not math.isclose(stats[k], old[k], abs_tol=1e-12):
                raise ValueError("Different energy or velocity residual")
            old[k] = stats[k]
        if stats != old:
            raise ValueError("Different motion report")
    else:
        atomic_json(a.report, stats)
    print(a.report, digest(a.report), stats["positions"], "atomic positions and velocities")


if __name__ == "__main__":
    main()
