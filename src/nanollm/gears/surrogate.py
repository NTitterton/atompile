"""Bicubic energy interpolation for screening stacked S8–S16 transmissions.

This search approximation assumes a warm start, parallel tracks, nominal
interaction widths and parameters on the precalculated mounting grid.
Use reversing.simulate to score a machine on the original atomistic model.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import backdrive as b
from . import dynamics, response

LIBRARY = Path(__file__).with_name("_surrogate.so")
QUANTITIES = (
    "completion",
    "initial_phase_teeth",
    "peak_phase_teeth",
    "min_r_over_sigma",
    "peak_reaction_nn",
    "ratio_fraction",
    "positive_work_ev",
    "net_work_ev",
    "load_work_ev",
    "delta_energy_ev",
    "energy_error_fraction",
    "delivery_fraction",
)
STATUSES = ("unseated", "completed", "slipped", "collision")


@lru_cache(maxsize=1)
def native():
    lib = ctypes.CDLL(str(LIBRARY))

    def array(ndim):
        return np.ctypeslib.ndpointer(
            dtype=np.float64, ndim=ndim, flags=("C_CONTIGUOUS", "ALIGNED")
        )

    i, d = ctypes.c_int, ctypes.c_double
    shared = [array(4), i, i, i, array(1)]
    lib.inspect_pair.argtypes = [*shared, i, array(2), array(2)]
    lib.inspect_pair.restype = i
    lib.screen_pair.argtypes = [*shared, i, i, d, d, d, d, array(1)]
    lib.screen_pair.restype = i
    return lib


@lru_cache(maxsize=2)
def inertia(key):
    base = b.bodies(response.BASE)
    target = base.driver if key == "S16" else base.follower
    return 2 * target.inertia * dynamics.INERTIA_CONVERSION


def setup(p, t):
    if (
        (p.small, p.large, p.register) != (53, 59, 0)
        or p.stagger is None
        or abs(p.trim) > 0.0625
        or t.scale != 1
        or t.ds
        or t.dz
        or t.cold
    ):
        raise ValueError("Expected a nominal parallel two-track search design")
    height = p.axial if p.upper_axial is None else p.upper_axial
    a = response.field_index(t.input, p.span, p.axial)
    c = response.field_index(t.input, p.span, height)
    # Exchange changes the controlled angle. The trim now shifts both that
    # angle and the engagement error. The common start changes sign too.
    if t.input == "S16":
        vec = [math.tau / 16, math.tau / 8, -t.start, p.stagger + p.trim, p.trim]
    else:
        vec = [math.tau / 8, math.tau / 16, t.start, -p.stagger, p.trim]
    return a, c, np.array([*vec, p.span], dtype=np.float64)


@dataclass
class Fields:
    values: np.ndarray

    def __post_init__(self):
        if (
            self.values.ndim != 4
            or self.values.shape[1:] != (512, 129, 8)
            or self.values.dtype != np.float64
            or not self.values.flags.c_contiguous
            or not 1 <= len(self.values) <= 512
            or not np.isfinite(self.values).all()
        ):
            raise ValueError("Unexpected surface array")

    @classmethod
    def load(cls, folder=response.FIELDS):
        return cls(response.open_fields(folder))

    def inputs(self, p, t):
        if self.values.shape[1:] != (512, 129, 8) or self.values.ndim != 4:
            raise ValueError("Changed surface buffers")
        return self.values, len(self.values), *setup(p, t)

    def contacts(self, p, t, points):
        qe = np.ascontiguousarray(points, dtype=np.float64)
        if qe.ndim != 2 or qe.shape[1] != 2 or not 0 < len(qe) <= 1_000_000:
            raise ValueError("Expected driver travel and error in tooth pitches")
        out = np.empty((len(qe), 7))
        if (
            native().inspect_pair(*self.inputs(p, t), len(qe), qe, out)
            or not np.isfinite(out).all()
        ):
            raise ValueError("Unsupported surrogate query")
        return out

    def screen(self, p, t, substeps=512):
        if type(substeps) is not int or not 64 <= substeps <= 4096:
            raise ValueError("Invalid interpolation time step")
        out = np.zeros(len(QUANTITIES))
        result = native().screen_pair(
            *self.inputs(p, t),
            t.pitches,
            substeps,
            t.pitch,
            t.load / EV_TO_PN_NM,
            inertia(t.input),
            EV_PER_ANGSTROM_TO_NN,
            out,
        )
        if not 0 <= result < len(STATUSES) or not np.isfinite(out).all():
            raise ValueError("Invalid surrogate drive")
        measured = dict(zip(QUANTITIES, out.tolist(), strict=True))
        if result == 0:
            measured = {k: 0.0 if k == "completion" else None for k in measured}
        elif result != 1:
            measured.update({k: None for k in QUANTITIES[5:]})
        return dict(status=STATUSES[result], **measured)
