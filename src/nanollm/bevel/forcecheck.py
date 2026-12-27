"""Fixed-coordinate force comparisons on the public right-angle assembly."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN as NN

from . import geometry, relaxed

PROTOCOL = Path("configs/bevel-forces.json")
PIN = "85fa7530ebd41de48553730aa6d7d9c877274457c1ce86d15785184ab59e14db"
DATA = Path("artifacts/experiments/bevel-flex")
RUNS = Path("runs/bevel-forces")
CALIBRATION = Path("reports/bevel-force-precision.json")


def settings():
    if digest(PROTOCOL) != PIN:
        raise ValueError("Changed comparison protocol")
    return json.loads(PROTOCOL.read_text())


def inputs(directory=DATA):
    return Snapshot(directory, sha256=settings()["source"]["manifest"])


def output():
    return np.isin(geometry.assembly().chunks, (0, 3))


def resultant(f):
    """Sum over the entire output side before computing a norm. Includes any distant interactions."""
    if f.shape[-2:] != (relaxed.N, 3) or not np.isfinite(f).all():
        raise ValueError("Expected a full finite force array")
    return NN * f[..., output(), :].sum(axis=-2, dtype=np.float64)


def imbalance(f):
    return float(NN * np.linalg.norm(f.sum(axis=-2, dtype=np.float64), axis=-1).max())


def frames(db):
    """Keep both arms at every eligible peak, including the partial installations."""
    spec = settings()["source"]
    count = 0
    for edge, initial, final in relaxed.pairs(db):
        info = initial.info
        if (
            edge["support"] != "anchors"
            or info["stage"] != spec["stage"]
            or info["design"] not in (spec["reference"], spec["selected"])
        ):
            continue
        if final is None:
            continue
        yield initial
        yield final
        count += 2
    if count != spec["states_with_forces"]:
        raise ValueError("Unexpected coverage")


def array_hash(energy, force, charge):
    h = hashlib.sha256()
    for array, layout in ((energy, "<f8"), (force, "<f4"), (charge, "<f4")):
        h.update(np.asarray(array, dtype=layout, order="C").tobytes())
    return h.hexdigest()


def validate(energy, force, charge):
    if (
        energy.shape != (4,)
        or energy.dtype != np.float64
        or force.shape != (4, relaxed.N, 3)
        or force.dtype != np.float32
        or charge.shape != (4, relaxed.N)
        or charge.dtype != np.float32
        or not np.isfinite(charge).all()
        or not np.isfinite(energy).all()
        or not np.isfinite(force).all()
    ):
        raise ValueError("Expected all four member predictions")


def load(path, info, run_id):
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != {"energy", "force", "charge", "state", "source", "sha256", "run"}:
            raise ValueError("Unexpected prediction file")
        e, f, q = raw["energy"], raw["force"], raw["charge"]
        validate(e, f, q)
        if (
            raw["state"].item() != info["state_id"]
            or raw["source"].item() != info["array_sha256"]
            or raw["run"].item() != run_id
            or raw["sha256"].item() != array_hash(e, f, q)
        ):
            raise ValueError("Mismatched state, receipt or prediction")
    return e, f, q
