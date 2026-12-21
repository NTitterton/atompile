"""Apply the same four AIMNet2 models as the nanotube test to each capped fragment."""

from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path

import numpy as np

from atompile import contact
from atompile.fetch import atomic_json, digest
from nanollm import neural

OFFSETS = sorted([*contact.OFFSETS, -2, 2])


def sample(model, positions, z, unit, h):
    # Keep one common origin across displacements. AIMNet takes float32 coordinates.
    xyz = positions - positions.mean(axis=0)
    path = np.repeat(xyz[None], len(OFFSETS), axis=0)
    path[:, h] += np.array(OFFSETS)[:, None] * unit / 1000
    mid = OFFSETS.index(0)
    batches = list(model.batches(path, z, batch=4))
    energy, forces = [np.concatenate(group, axis=1) for group in zip(*batches, strict=True)]
    if energy.shape != (4, len(path)) or forces.shape != (*energy.shape, len(z), 3):
        raise ValueError("Missing ensemble prediction")
    # Independently reverse atom order and cyclically permute axes, translate, run one frame.
    rotation = np.eye(3)[[1, 2, 0]]
    transformed = (xyz[::-1] @ rotation) + [0.1, 0.2, -0.3]
    e, f = next(model.batches(transformed[None], z[::-1].copy(), batch=1))
    equivariance = float(np.max(abs(forces[:, mid] - f[:, 0, ::-1] @ rotation.T)))
    energy_drift = float(np.max(abs(e[:, 0] - energy[:, mid])))
    imbalance = float(np.max(np.linalg.norm(forces.sum(axis=2), axis=-1)))
    projection = forces[:, :, h] @ unit
    estimate = (energy[:, mid - 1] - energy[:, mid + 1]) / 0.004
    error = float(np.max(abs(projection[:, mid] - estimate)))
    checks = dict(
        max_transform_force_ev_a=equivariance,
        max_transform_energy_ev=energy_drift,
        max_net_force_ev_a=imbalance,
        max_derivative_error_ev_a=error,
    )
    if max(equivariance, energy_drift, imbalance) > 0.005 or error > 0.02:
        raise ValueError(f"Check against equivalent input or energy differences failed {checks}")
    return dict(
        checks=checks,
        energy_ev=energy.tolist(),
        projected_ev_a=projection.tolist(),
        force_ev_a=forces[:, mid].tolist(),
    )


def predict(root, dest):
    import torch

    if torch.get_num_threads() != 1:
        raise ValueError("Use OMP_NUM_THREADS=1")
    src = root / "inputs/index.json"
    index = contact.load(src)
    if set(index["files"]) != contact.keyset():
        raise ValueError("Need the full three-shell set")
    if dest.exists():
        raise FileExistsError(dest)
    data = dict(
        version="ensemble-probe-v1",
        index=digest(src),
        predictor=digest(Path(__file__)),
        interface=digest(Path(neural.__file__)),
        checkpoints=neural.HASHES,
        model=neural.MODEL,
        revision=neural.REVISION,
        packages={p: importlib.metadata.version(p) for p in ["torch", "aimnet", "numpy"]},
        device="cpu",
        offsets_milliangstrom=OFFSETS,
        fragments={},
    )
    model = neural.Ensemble(device="cpu")
    for key in sorted(contact.keyset()):
        row, sha, xyz, unit = contact.reference(root, index, key)
        t = row["topology"]
        stats = sample(model, xyz, np.array(t["numbers"]), unit, t["center"][0])
        data["fragments"][key] = dict(input_sha256=sha, **stats)
        y = np.array(stats["projected_ev_a"])[:, OFFSETS.index(0)]
        print(key, y.mean().round(5), y.std().round(5), stats["checks"], flush=True)
    atomic_json(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("runs/electrons/aimnet.json"))
    args = p.parse_args()
    predict(args.root, args.dest)
