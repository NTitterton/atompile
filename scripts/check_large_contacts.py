"""Recover each sampled S16-S32 pose and recompute its interactions from the atom graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json
from atompile.rotors import LargeRig
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN

POWERED = (
    "contact_energy_ev",
    "fx_ev_a",
    "fy_ev_a",
    "fz_ev_a",
    "driver_contact_torque_ev",
    "follower_contact_torque_ev",
    "min_r_over_sigma",
)
SPEED = ("energy_ev", "reaction_nn", "drive_torque_ev", "contact_torque_ev", "min_r_over_sigma")


def compare(rig, row, powered):
    """Use direct cross-rotor contacts, independent of the trajectory neighbor list."""
    sample = row["samples"]
    if not sample:
        if row["status"] != "unseated":
            raise ValueError("Lost trajectory")
        return 0, None
    names = POWERED if powered else SPEED
    pair = rig.measured(row)
    expected = np.array([[p[k] for k in names] for p in sample])
    angles = ("driver_rad", "follower_rad") if powered else ("drive_rad", "output_rad")
    poses = np.array(
        [
            [
                s[angles[0]],
                s[angles[1]],
                pair.mount.span + s.get("travel_angstrom", 0.0),
                pair.mount.axial,
            ]
            for s in sample
        ]
    )
    np.testing.assert_allclose(pair.pose, poses[0], atol=1e-11, rtol=0)
    for i in {0, len(poses) // 2, len(poses) - 1}:
        stored = rig.measured(row, step=sample[i]["step"])
        np.testing.assert_array_equal(stored.pose, poses[i])
    response = pair.mesh.contacts(poses, scale=pair.scale)
    if powered:
        actual = response[:, [0, 1, 2, 3, 4, 5, 7]]
    else:
        reaction = np.linalg.norm(response[:, 1:4], axis=1) * EV_PER_ANGSTROM_TO_NN
        actual = np.column_stack(
            [response[:, 0], reaction, -response[:, 4], response[:, 5], response[:, 7]]
        )
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid sampled contact")
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-8)
    return len(sample), np.max(np.abs(actual - expected), axis=0)


def audit(rig, table, limit=None):
    powered = table == "large_motor"
    names = POWERED if powered else SPEED
    maximum = np.zeros(len(names))
    total = 0
    count = 0
    reader = rig.table(table, "diagnostic")
    if limit is None and reader.metadata.num_rows != 384:
        raise ValueError("Expected all 384 installations")
    for batch in reader.iter_batches(batch_size=8):
        for r in batch.to_pylist():
            size, error = compare(rig, r, powered)
            total += size
            if error is not None:
                maximum = np.maximum(maximum, error)
            count += 1
            if count % 32 == 0:
                print(table, count, "drives", total, "samples", flush=True)
            if count == limit:
                break
        if count == limit:
            break
    return dict(
        rows=count,
        samples=total,
        max_absolute_error=dict(zip(names, maximum.tolist(), strict=True)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error("Limit must be positive")
    rig = LargeRig(a.snapshot, sha256=a.sha256)
    result = dict(
        snapshot=rig.sha256,
        limit=a.limit,
        tables={table: audit(rig, table, a.limit) for table in ("long_drive", "large_motor")},
    )
    if a.report:
        atomic_json(a.report, result)
    print(json.dumps(result))
