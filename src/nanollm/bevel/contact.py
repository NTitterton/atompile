"""Direct C contacts and an independent sparse-distance reference."""

from __future__ import annotations

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import LIMIT

SOURCE = Path(__file__).with_name("right_angle.c")
OPTIONS = (
    "-std=c11",
    "-O3",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-ffp-contract=off",
    "-fPIC",
    "-shared",
)
ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
SINGLE = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))


@lru_cache(maxsize=1)
def library():
    """Build this source in isolation and let the OS release it at process exit."""
    with TemporaryDirectory() as d:
        target = Path(d) / "right_angle.so"
        subprocess.run(["cc", *OPTIONS, str(SOURCE), "-lm", "-o", str(target)], check=True)
        kernel = ctypes.CDLL(str(target))
    kernel.bevel_scan.argtypes = [
        ctypes.c_int,
        ARRAY,
        ctypes.c_int,
        ARRAY,
        ctypes.c_int,
        ARRAY,
        ARRAY,
    ]
    kernel.bevel_scan.restype = ctypes.c_int
    kernel.bevel_support.argtypes = [ctypes.c_int, ARRAY, ctypes.c_int, SINGLE, ARRAY]
    kernel.bevel_support.restype = ctypes.c_int
    kernel.bevel_drive.argtypes = [
        ctypes.c_int,
        ARRAY,
        ctypes.c_int,
        ARRAY,
        ctypes.c_int,
        ARRAY,
        ARRAY,
        ctypes.c_int,
        SINGLE,
        ARRAY,
    ]
    kernel.bevel_drive.restype = ctypes.c_int
    return kernel


def packed(array, ncols):
    arr = np.require(array, dtype=np.float64, requirements=["C", "A"])
    if (
        arr.ndim != 2
        or arr.shape[1] != ncols
        or not 1 <= len(arr) <= 5_000_000
        or not np.isfinite(arr).all()
    ):
        raise ValueError("Invalid scan array")
    return arr


def scan(a, b, angles):
    a, b = packed(a, 10), packed(b, 10)
    poses = packed(angles, 2)
    out = np.empty((len(poses), 8))
    if library().bevel_scan(len(a), a, len(b), b, len(poses), poses, out):
        raise ValueError("Invalid input or contact list too large")
    if not np.isfinite(out).all():
        raise ValueError("Invalid contact result")
    return out


def oracle(assembly, mount, alpha, beta, interface="mesh"):
    """Check the original coordinates, including atoms omitted by the C path."""
    gears = (assembly.drive, assembly.output)
    x = assembly.xyz.copy()
    centers = []
    for p, d, t in zip(gears, assembly.offsets(mount), (alpha, beta), strict=True):
        x[p.gear_ids] = (
            Rotation.from_rotvec(p.axis * t).apply(x[p.gear_ids] - p.center) + p.center + d
        )
        x[p.tube_ids] += d
        centers.append(p.center + d)
    if interface == "mesh":
        i, j = gears[0].gear_ids, gears[1].gear_ids
        ca, cb = centers
        u, v = gears[0].axis, gears[1].axis
    else:
        k = {"drive": 0, "output": 1}[interface]
        i, j = gears[k].tube_ids, gears[k].gear_ids
        ca = cb = centers[k]
        u, v = np.zeros(3), gears[k].axis
    edges = cKDTree(x[i]).sparse_distance_matrix(cKDTree(x[j]), LIMIT + 1e-6, output_type="ndarray")
    a, b = i[edges["i"]], j[edges["j"]]
    h = np.asarray(assembly.numbers == 1, dtype=np.int8)
    k = h[a] + h[b]
    scale = np.array([3.4, 3.025, 2.65])[k]
    eps = 4 * np.array([0.002843732471143, 0.002064935027177, 0.001499422575693])[k]
    dist = edges["v"]
    valid = dist < 3 * scale
    if not valid.any():
        return np.array([0.0] * 6 + [1000.0, 1000.0])
    a, b, scale, eps, dist = [values[valid] for values in (a, b, scale, eps, dist)]
    r = np.maximum(dist, 0.5)
    t = np.clip((r / scale - 2.16) / 0.84, 0, 1)
    w = (1.0 - t) ** 2 * (1.0 + 2 * t)
    p = (scale / r) ** 6
    energy = eps * p * (p - 1.0)
    f = (6 * eps * p * (2 * p - 1.0) * w / r + energy * 6 * t * (1.0 - t) / (0.84 * scale)) / r
    force = (x[b] - x[a]) * f[:, None]
    ta = -np.cross(x[a] - ca, force).sum(0) @ u
    tb = np.cross(x[b] - cb, force).sum(0) @ v
    return np.array([energy @ w, *force.sum(0), ta, tb, dist.min(), (dist / scale).min()])
