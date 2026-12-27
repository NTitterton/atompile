"""Check the C boundary in a private build, regardless of any installed library."""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from nanollm import features

SRC = Path(features.__file__).resolve().parent
PTR = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")


def build(directory, name):
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if not compiler:
        pytest.skip("Requires a C compiler")
    src = SRC / (name + ".c")
    dst = directory / (src.stem + ".so")
    subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-fPIC",
            "-shared",
            src,
            "-lm",
            "-o",
            dst,
        ],
        check=True,
    )
    return ctypes.CDLL(str(dst))


def test_checked_contact_entry(tmp_path):
    checked = build(tmp_path, "gears/contact_checked")
    assert not hasattr(checked, "screened_contacts")
    safe = checked.contacts
    original = build(tmp_path, "gears/contact").contacts
    n = ctypes.c_int
    for fn in (safe, original):
        fn.argtypes = [n, PTR, n, PTR, n, PTR, ctypes.c_double, PTR]
        fn.restype = n
    rng = np.random.default_rng(100)
    a, b = [np.column_stack((rng.normal(size=(k, 3)), np.arange(k) % 2)) for k in (20, 30)]
    poses = rng.normal(size=(64, 4))
    poses[:, 2] = np.linspace(4.0, 12.0, 64)
    args = [len(a), a, len(b), b, len(poses), poses, 1.0]
    out = np.empty((64, 8))
    other = np.empty_like(out)
    assert original(*args, other) == 0
    assert safe(*args, out) == 0
    np.testing.assert_array_equal(out, other)
    out.fill(-99)
    for i, bad in ((0, -1), (2, 0), (4, 0), (6, 0), (6, np.inf), (6, np.nan)):
        assert safe(*args[:i], bad, *args[i + 1 :], out) != 0
    for i, col, bad in (
        (1, 3, 2),
        (3, 3, 0.1),
        (3, 0, np.nan),
        (1, 1, np.inf),
        (5, 0, np.nan),
        (5, 2, 0),
    ):
        malformed = args[i].copy()
        malformed[-1, col] = bad
        assert safe(*args[:i], malformed, *args[i + 1 :], out) != 0
    assert (out == -99).all()


def test_pair_kernel_rejects_undefined_values(tmp_path):
    pair = build(tmp_path, "pairs").pair_basis
    n, d = ctypes.c_size_t, ctypes.c_double
    pair.argtypes = [n, PTR, n, PTR, d, d, PTR]
    pair.restype = None
    a = np.array([[0.0, 0.0, 0.0, 0.0]])
    for site in (
        (0.0, 0.0, 0.0, 1.0),
        (1.0, 2.0, 3.0, -1.0),
        (1.0, np.inf, 2.0, 1.0),
        (2.0, 0.0, 0.0, np.nan),
    ):
        out = np.zeros((5, 6))
        pair(1, a, 1, np.array([site]), 0.0, 0.0, out)
        assert np.isnan(out[0, 0])
