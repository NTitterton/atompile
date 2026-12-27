"""Atomistic features computed without simulated labels, in the generated bearing frame."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import Bearing
from .lammps import PROBES, SAMPLES

# Six of 73 angles, independent of results. A small basis for inter-wall forces only.
ANGLES = (0, 13, 26, 37, 51, 63)
SIGMA = np.array([3.4, 3.025, 2.65])
KERNEL = Path(__file__).with_name("_pairs.so")


@lru_cache(maxsize=1)
def _library():
    fn = ctypes.CDLL(str(KERNEL)).pair_basis
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ctypes.c_size_t,
        ptr,
        ctypes.c_size_t,
        ptr,
        ctypes.c_double,
        ctypes.c_double,
        ptr,
    ]
    fn.restype = None
    return fn


def pair_basis(a, b, center, *, native=None):
    """Sum switched powers and their negative derivatives for CC, CH and HH contacts.

    The fitted coefficients are shared across energy, force and torque. This is a
    basis expansion, with no distances or energies from the LAMMPS referee.
    """
    a, b = (np.ascontiguousarray(x, dtype=np.float64) for x in (a, b))
    center = np.asarray(center, dtype=np.float64)
    if center.shape not in ((2,), (3,)) or not np.isfinite(center).all():
        raise ValueError("Expected a finite 2D or 3D rotation center")
    for part in (a, b):
        if (
            part.ndim != 2
            or part.shape[1] != 4
            or not ((part[:, 3] == 0) | (part[:, 3] == 1)).all()
            or not np.isfinite(part).all()
        ):
            raise ValueError("Expected rows [x,y,z,is_hydrogen]")
    if native or (native is None and KERNEL.exists()):
        out = np.zeros((5, 6))
        _library()(len(a), a, len(b), b, center[0], center[1], out)
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = _numpy_basis(a, b, center)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite basis, possible overlapping atoms")
    return out


def _numpy_basis(a, b, center):
    # Portable path, also used as an independent check of the optional kernel.
    d = a[:, None, :3] - b[None, :, :3]
    d2 = np.einsum("ijk,ijk->ij", d, d)
    if np.any(d2 == 0) or not np.isfinite(d2).all():
        raise ValueError("Nonfinite distance or overlapping atoms")
    k = (a[:, None, 3] + b[None, :, 3]).astype(int)
    i, j = np.nonzero(d2 < 9 * SIGMA[k] ** 2)
    d, d2, k = d[i, j], d2[i, j], k[i, j]
    s = SIGMA[k]
    r = np.sqrt(d2)
    t = np.clip((r - 2.16 * s) / (0.84 * s), 0, 1)
    sw = 1.0 - t * t * (3.0 - 2.0 * t)
    grad = 6.0 * t * (1.0 - t) / (0.84 * s * r)
    moment = (a[i, 0] - center[0]) * d[:, 1] - (a[i, 1] - center[1]) * d[:, 0]
    out = np.empty((5, 6))
    for m, p in enumerate((6, 12)):
        v = (s / r) ** p
        scale = v * (p * sw / d2 + grad)
        for row, weight in enumerate(
            (v * sw, *(scale * d[:, axis] for axis in range(3)), scale * moment)
        ):
            out[row, m::2] = np.bincount(k, weights=weight, minlength=3)
    return out


def basis(b: Bearing):
    """[4 probes, 6 poses, 5 observables, 6 basis coefficients]."""
    return basis_parts(b.parts(), b.shaft.n)


def basis_parts(parts, symmetry):
    a, c = parts
    outer = np.column_stack((c.xyz, c.numbers == 1))
    phi = np.array(ANGLES) * (2 * np.pi / (symmetry * SAMPLES))
    out = np.empty((len(PROBES), len(phi), 5, 6))
    for i, angle in enumerate(phi):
        co, si = np.cos(angle), np.sin(angle)
        rot = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])
        moved = a.xyz @ rot.T
        for j, offset in enumerate(PROBES):
            inner = np.column_stack((moved + offset, a.numbers == 1))
            out[j, i] = pair_basis(inner, outer, offset)
    return out


def fit_interactions(x, y):
    """Least squares only on training structures. Balance different observable scales."""
    if x.shape[:-1] != y.shape or x.shape[-2:] != (5, 6):
        raise ValueError("Mismatched position and target frames")
    scales = np.array([10.0, 5.0, 5.0, 1.0, 0.05])
    a = (x / scales[:, None]).reshape(-1, 6)
    z = (y / scales).ravel()
    coeff, _, rank, _ = np.linalg.lstsq(a, z, rcond=None)
    if rank < 6 or not np.isfinite(coeff).all():
        raise ValueError("Insufficient independent contacts")
    return coeff


def bases(items, cache: Path | None = None):
    """Optional local cache, keyed by geometry, basis implementation and pose grid."""
    import hashlib

    if cache is None:
        return np.stack([basis(b) for b in items])
    digest = hashlib.sha256()
    for file in ("features.py", "pairs.c", "geometry.py"):
        digest.update(Path(__file__).with_name(file).read_bytes())
    digest.update(str((PROBES, SAMPLES, [b.key for b in items])).encode())
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest.hexdigest() + ".npy")
    if not path.exists():
        x = np.stack([basis(b) for b in items])
        np.save(path, x)
    return np.load(path, allow_pickle=False)
