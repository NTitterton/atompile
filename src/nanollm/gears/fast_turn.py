"""Estimate a rigid gear cycle on the stationary AtomPile contact grid.

The approximation never calls a direct integrator or looks up an outcome.
Build its kernel only for the lifetime of the current process.
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from .dynamics import INERTIA_CONVERSION
from .surface import DEVIATION, STEPS

CODE = Path(__file__).with_suffix(".c")
FLAGS = ("-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror")
TICKS = 512
STATES = ("unseated", "collision", "slipped", "completed")
OUTPUTS = (
    "status",
    "steps",
    "completion",
    "initial_phase_teeth",
    "peak_phase_teeth",
    "ratio_fraction",
    "peak_reaction_nn",
    "min_r_over_sigma",
    "energy_error_fraction",
    "delivery_fraction",
    "net_work_ev",
    "load_work_ev",
    "positive_work_ev",
    "delta_energy_ev",
    "force_peak_turn",
    "force_peak_phase",
)
READINGS = ("energy_ev", "motor_ev", "output_ev", "radial_ev_a", "axial_ev_a", "gap")


@lru_cache(maxsize=1)
def kernel():
    """Use private C code from this package with contraction disabled on both hosts."""
    cc = shutil.which(os.environ.get("CC", "cc"))
    if not cc:
        raise ValueError("Set CC to a C11 compiler for the interpolated screen")
    with TemporaryDirectory() as root:
        path = Path(root) / "fast-turn.so"
        subprocess.run([cc, *FLAGS, str(CODE), "-lm", "-o", str(path)], check=True)
        native = ctypes.CDLL(str(path))
    i, f = ctypes.c_int, ctypes.c_double

    def arr(n):
        return np.ctypeslib.ndpointer(dtype=np.float64, ndim=n, flags=("C_CONTIGUOUS", "ALIGNED"))

    native.fast_inspect.restype = i
    native.fast_inspect.argtypes = (arr(3), i, f, f, arr(2), i, arr(2))
    native.fast_drive.restype = i
    native.fast_drive.argtypes = (arr(3), i, arr(1), i, i, arr(1), arr(1))
    return native


def prepare(grid, a, b):
    """E, two interval slopes, their mixed derivative, Fx, Fz and clearance."""
    z = np.asarray(grid, dtype=np.float64)
    if (
        z.ndim != 3
        or z.shape[1:] != (49, 8)
        or z.shape[0] % 12
        or not 12 <= len(z) <= 1536
        or not np.isfinite(z).all()
        or (z[..., 7] < 0).any()
        or not (0 < a < 7 and 0 < b < 7)
        or STEPS != 12
        or not np.array_equal(DEVIATION, np.arange(-24, 25) * 0.015)
    ):
        raise ValueError("Invalid periodic contact grid")
    x = (b * z[..., 5] - a * z[..., 4]) / STEPS
    y = -0.015 * b * z[..., 5]
    dx = (np.roll(y, -1, axis=0) - np.roll(y, 1, axis=0)) * 0.5
    dy = np.gradient(x, axis=1)
    return np.stack(
        (z[..., 0], x, y, 0.5 * (dx + dy), z[..., 1], z[..., 3], np.minimum(z[..., 7], 1.5)),
        axis=-1,
    )


def mix(z, spacing, axial):
    """Bilinear interpolation inside a single gear pair's 25 by 13 static grid."""
    if (
        z.ndim != 5
        or z.shape[:2] != (25, 13)
        or z.shape[-2:] != (49, 8)
        or not -1 < spacing < 25
        or not -1 < axial < 13
    ):
        raise ValueError("Invalid request for an offset grid")
    x = min(24.0, max(0.0, float(spacing)))
    y = min(12.0, max(0.0, float(axial)))
    i, j = min(23, int(x)), min(11, int(y))
    u, v = x - i, y - j
    if u == v == 0:
        return z[i, j]
    # Accumulate in float64 even if the published samples are float32.
    output = np.zeros(z.shape[2:], np.float64)
    for a, s in enumerate((1 - u, u)):
        for b, t in enumerate((1 - v, v)):
            if s * t:
                output += np.multiply(z[i + a, j + b], s * t, dtype=np.float64)
    return output


@lru_cache(maxsize=8)
def ramp(n):
    if type(n) is not int or n % 2 or not 16 <= n <= 4096:
        raise ValueError("Invalid number of steps per pitch")
    s = np.arange(n) / n
    u = np.round(0.5 * (s - np.sin(np.pi * s) / np.pi), 13)
    u.setflags(write=False)
    return u


@dataclass(frozen=True)
class Pair:
    a: float
    b: float
    pitches: int
    inertia: float

    def __post_init__(self):
        if (
            type(self.pitches) is not int
            or not 1 <= self.pitches <= 128
            or not (0 < self.a < 7 and 0 < self.b < 7 and 1e-8 < self.inertia < 1e9)
        ):
            raise ValueError("Invalid rotor parameters")

    @classmethod
    def read(cls, mesh):
        return cls(
            float(mesh.driver.period),
            float(mesh.follower.period),
            math.lcm(mesh.driver.teeth, mesh.follower.teeth),
            float(format(mesh.follower.inertia * INERTIA_CONVERSION, ".13g")),
        )


class Screen:
    def __init__(self, pair, span, raw, *, scale=1.0):
        if (
            not isinstance(pair, Pair)
            or not 1 < span < 300
            or not 0.95 <= scale <= 1.05
            or len(raw) != pair.pitches * STEPS
        ):
            raise ValueError("Different mounting or repeat length")
        self.params = pair
        self.span = float(span)
        self.scale = float(scale)
        self.data = np.require(
            prepare(raw, pair.a, pair.b), dtype=np.float64, requirements=["C", "A"]
        )
        self.data.setflags(write=False)
        self._kernel = kernel()

    def _checked(self):
        if self.data.shape != (self.params.pitches * STEPS, 49, 7):
            raise ValueError("Wrong interpolation buffer")
        return self.data

    def inspect(self, poses):
        v = np.require(poses, dtype=np.float64, requirements=["C", "A"])
        if v.ndim != 2 or v.shape[1] != 2 or not 1 <= len(v) <= 1_000_000:
            raise ValueError("Provide input angle and error in teeth")
        p = np.empty((len(v), len(READINGS)))
        g = self._checked()
        if self._kernel.fast_inspect(g, len(g), self.params.a, self.params.b, v, len(v), p):
            raise ValueError("Outside the tabulated contact field")
        return p

    def drive(self, load, pitch, *, cold=False, ticks=TICKS):
        if not 0 < abs(load) <= 1e5 or not 1 <= pitch <= 500 or type(cold) is not bool:
            raise ValueError("Invalid driver or load")
        rise = ramp(ticks)
        m = self.params
        drag = abs(load / EV_TO_PN_NM) * pitch / m.b
        dt = pitch / ticks
        decay = float(format(math.exp(-dt * drag / m.inertia), ".15g"))
        settings = np.asarray(
            [
                m.a,
                m.b,
                self.span,
                dt,
                m.inertia,
                decay,
                load / EV_TO_PN_NM,
                self.scale,
                EV_PER_ANGSTROM_TO_NN,
            ],
            dtype=np.float64,
        )
        g = self._checked()
        out = np.empty(len(OUTPUTS))
        if self._kernel.fast_drive(g, len(g), settings, ticks, int(cold), rise, out):
            raise ValueError("Unstable interpolated dynamics")
        return out
