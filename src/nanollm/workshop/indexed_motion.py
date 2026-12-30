"""Approximate rigid motion on a conservative interpolation of the indexed fields."""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import digest
from nanollm.gears import dynamics

from . import indexed_fields as src

p, t, m = src.p, src.t, src.motion
NATIVE = Path(__file__).with_suffix(".c")
KERNEL = "bd120433e2efc87cc1039d17f1e38bf54dd9a032afbb0e7df6db559c61578a72"
FLAGS = ("-std=c11", "-Wall", "-Wextra", "-Werror", "-O3", "-fPIC", "-ffp-contract=off")
STEPS = (1, 2, 4, 8, 16)
LAGS = (1, 2, 5, 10)
COUNT = 128
WIDTH = 16


@lru_cache(maxsize=1)
def native():
    if NATIVE.is_symlink() or digest(NATIVE) != KERNEL:
        raise ValueError("Changed indexed motion source")
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    with TemporaryDirectory(prefix="indexed-motion-") as temp:
        lib = Path(temp) / "motion.so"
        subprocess.run(["cc", *flags, *FLAGS, str(NATIVE), "-o", str(lib), "-lm"], check=True)
        dll = ctypes.CDLL(str(lib))

    def array(dim, integer=False, write=False):
        flags = ["C_CONTIGUOUS", "ALIGNED"]
        if write:
            flags.append("WRITEABLE")
        return np.ctypeslib.ndpointer(
            dtype=np.int32 if integer else np.float64, ndim=dim, flags=tuple(flags)
        )

    i, d = ctypes.c_int, ctypes.c_double
    dll.im_add.argtypes = [i, i, array(1, True), i, array(2, True), array(3), array(3, write=True)]
    dll.im_coeff.argtypes = [i, i, array(3, write=True)]
    dll.im_points.argtypes = [i, i, array(3), i, array(2), array(2, write=True)]
    dll.im_drive.argtypes = [i, i, array(3), i, array(1, True), d, array(1), array(2, write=True)]
    for fn in ("im_add", "im_coeff", "im_points", "im_drive"):
        getattr(dll, fn).restype = i
    return dll


def shape(step, lag):
    if type(step) is not int or type(lag) is not int or step not in STEPS or lag not in LAGS:
        raise ValueError("Wrong pitch or lag stride")
    return src.Q * 16 // step, (src.LAGS - 1) // lag + 1, 8


def check(grid):
    if (
        grid.shape not in {shape(a, b) for a in STEPS for b in LAGS}
        or grid.dtype != np.float64
        or not grid.flags.c_contiguous
        or not grid.flags.aligned
    ):
        raise ValueError("Wrong interpolator dimensions")
    return grid.shape[:2]


def convert(raw):
    if not raw.flags.writeable or native().im_coeff(*check(raw), raw):
        raise ValueError("Invalid node channels")
    raw.setflags(write=False)
    return raw


def combine(blocks, name, step, lag):
    p.number(name)
    digits = np.asarray(list(map(int, name)), dtype=np.int32)
    if len(blocks) != src.BLOCKS:
        raise ValueError("Missing angle block")
    grid = np.empty(shape(step, lag))
    width = src.SLAB // step
    for i, (base, loc, patch) in enumerate(blocks):
        if (
            base.shape != (src.SLAB, src.LAGS, 8)
            or loc.shape != (len(loc), 3)
            or len(loc) > src.SLAB * src.LAGS * 5
            or patch.shape != (len(loc), 4, 8)
        ):
            raise ValueError("Invalid field block")
        target = grid[i * width : (i + 1) * width]
        target[:] = base[::step, ::lag]
        if native().im_add(*grid.shape[:2], digits, len(loc), loc, patch, target):
            raise ValueError("Bad patch index")
    return grid


def points(grid, poses):
    xy = np.ascontiguousarray(poses, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not 0 < len(xy) <= 1_000_000:
        raise ValueError("Expected angle pairs")
    out = np.empty((len(xy), 5))
    if native().im_points(*check(grid), grid, len(xy), xy, out) or not np.isfinite(out).all():
        raise ValueError("Interpolation outside grid")
    return out


def parameters(machine):
    if (machine.driver.teeth, machine.follower.teeth) != (8, 16):
        raise ValueError("Different rotors")
    return np.array(
        [x.inertia * dynamics.INERTIA_CONVERSION for x in (machine.driver, machine.follower)]
        + [925 / t.TORQUE, t.FORCE, t.TORQUE],
        dtype=np.float64,
    )


def drive(grid, settings, interval, codes):
    codes = np.asarray(codes)
    if (
        codes.ndim != 1
        or not 1 <= len(codes) <= COUNT
        or codes.dtype.kind not in "iu"
        or (codes < 0).any()
        or (codes >= COUNT).any()
        or settings.shape != (5,)
        or type(interval) is not int
        or interval not in (5, 10, 20, 40)
    ):
        raise ValueError("Different motor request")
    selected = np.ascontiguousarray(codes, dtype=np.int32)
    output = np.empty((len(selected), WIDTH))
    if native().im_drive(
        *check(grid), grid, len(selected), selected, interval / 1000.0, settings, output
    ):
        raise ValueError("Invalid approximate trajectory")
    if not np.isfinite(output).all() or not np.isin(output[:, 0], range(4)).all():
        raise ValueError("Nonfinite or unknown result")
    return output


def try_design(blocks, name, step, lag, interval, codes):
    if not p.eligible(name):
        raise ValueError("Ineligible drawing")
    params = parameters(p.assembly(name)[0])
    grid = convert(combine(blocks, name, step, lag))
    return drive(grid, params, interval, codes)


def signature():
    return dict(
        kernel=KERNEL,
        flags=list(FLAGS),
        driver=digest(Path(__file__)),
        fields=digest(Path(src.__file__)),
    )


def fingerprint(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()
