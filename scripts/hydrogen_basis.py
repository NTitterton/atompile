"""Stream the forces on H and evaluate a conservative, short-range design matrix."""

from __future__ import annotations

import ctypes
import json
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import contact_coverage as coverage
import numpy as np

from atompile.fetch import digest
from atompile.records import as_numpy, exact_shape
from atompile.snapshot import Snapshot
from nanollm import hydrogen as h

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/hydrogen.json"
SOURCE = Path(__file__).with_suffix(".c")
CARBON = Path("artifacts/snapshots/v1/carbon")
CONTACTS = Path("artifacts/experiments/contact-training")
COLUMNS = (*coverage.COLUMNS, "geometry_sha256", "forces_ev_a", "split", "n_carbon")


def settings():
    cfg = json.loads(CFG.read_bytes())
    if (
        tuple(cfg["hc"]) != h.HC
        or tuple(cfg["cc"]) != h.CC
        or cfg["centers"] != [float(h.CENTERS[0]), h.STEP, len(h.CENTERS)]
        or abs(h.HC[-1] + h.CC[-1] - cfg["radius"]) > 1e-12
        or cfg["version"] != "atompile-hydrogen-v1"
        or cfg["scale"] <= 0
    ):
        raise ValueError("Changed linear basis or loss")
    return cfg


def identity():
    return {
        q.name: digest(q)
        for q in (
            CFG,
            Path(__file__),
            SOURCE,
            Path(h.__file__),
            Path(coverage.__file__),
            coverage.SOURCE,
        )
    }


def omitted(folder, cfg):
    data = Snapshot(folder, sha256=cfg["contacts"])
    keys = [
        r["geometry_sha256"]
        for b in data.batches("sites", "train", columns=["geometry_sha256", "preparation"])
        for r in b.to_pylist()
        if r["preparation"] == "damped"
    ]
    if len(keys) != 57 or len(set(keys)) != 56:
        raise ValueError("Changed compressed reference cohort")
    return set(keys)


@contextmanager
def kernel():
    with tempfile.TemporaryDirectory(prefix="atompile-hydrogen-") as folder:
        path = Path(folder) / "h.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-fPIC",
                "-ffp-contract=off",
                "-shared",
                str(SOURCE.resolve()),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).hydrogen_basis
        fn.argtypes = [ctypes.c_int32] * 4 + [
            np.ctypeslib.ndpointer(dtype=t, ndim=n, flags="C_CONTIGUOUS")
            for t, n in (
                (np.int32, 1),
                (np.int16, 1),
                (np.float64, 2),
                (np.uint8, 2),
                (np.float64, 3),
                (np.float64, 3),
            )
        ]
        fn.restype = ctypes.c_int
        yield fn


def design(fn, counts, numbers, positions, pbc, cells):
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or not 0 < len(counts) <= 32768
        or counts.min() <= 0
        or counts.max() > 100000
        or counts.sum() != len(numbers)
        or numbers.shape != (len(numbers),)
        or numbers.dtype.kind not in "iu"
        or np.any((numbers != 1) & (numbers != 6))
        or not 0 < len(numbers) < 2**31
        or positions.shape != (len(numbers), 3)
        or cells.shape != (len(counts), 3, 3)
        or pbc.shape != (len(counts), 3)
        or not np.array_equal(pbc, pbc.astype(bool))
        or not np.isfinite(positions).all()
        or not np.isfinite(cells).all()
    ):
        raise ValueError("Need complete carbon and hydrogen geometries")
    offsets = np.empty(len(counts) + 1, np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    centers = int((numbers == 1).sum())
    if centers > 131072:
        raise ValueError("Use smaller batches")
    out = np.zeros((centers, 3, h.WIDTH), np.float64)
    if not centers:
        return out
    code = fn(
        len(counts),
        len(numbers),
        centers,
        h.WIDTH,
        offsets,
        np.ascontiguousarray(numbers, np.int16),
        np.ascontiguousarray(positions, np.float64),
        np.ascontiguousarray(pbc, np.uint8),
        np.ascontiguousarray(cells, np.float64),
        out,
    )
    if code or not np.isfinite(out).all():
        raise ValueError(f"Invalid hydrogen design matrix, status {code}")
    return out


def records(snapshot, split, fn, *, batch=512, take=None):
    for raw in snapshot.batches(
        "carbon_forces", split, columns=list(COLUMNS), batch_size=batch, take=take
    ):
        n, z, x, pbc, cells = coverage.arrays(raw)
        nh = n - raw["n_carbon"].to_numpy()
        if (
            (nh < 0).any()
            or raw["split"].unique().to_pylist() != [split]
            or not np.array_equal(nh, np.add.reduceat((z == 1).astype(int), np.cumsum(n) - n))
            or not exact_shape(raw["forces_ev_a"], n)
        ):
            raise ValueError("Unmatched sites or wrong Carbon split")
        if not nh.sum():
            continue
        matrix = design(fn, n, z, x, pbc, cells)
        forces = (
            as_numpy(raw["forces_ev_a"].flatten().flatten()).reshape(-1, 3)[z == 1].astype(float)
        )
        if forces.shape != matrix.shape[:2] or not np.isfinite(forces).all():
            raise ValueError("Missing H labels")
        yield raw, nh, matrix, forces
