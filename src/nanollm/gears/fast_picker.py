"""Portable policies that learn when to trust the approximate dynamics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save

from . import fast_estimates as fe
from . import field_picker as static

VARIANTS = {"fast_gpt": "field", "fast": "contact"}
SEEDS = static.SEEDS


def shapes(arm):
    if arm not in VARIANTS:
        raise ValueError("Unknown motion policy")
    return static.shapes(VARIANTS[arm])


def layout(arm):
    if arm not in VARIANTS:
        raise ValueError("Unknown motion policy")
    return np.array([2, tuple(VARIANTS).index(arm), *SEEDS], np.int32)


def signature(estimates):
    if not isinstance(estimates, fe.Estimates):
        raise ValueError("Requires estimated motions")
    payload = estimates.data.astype("<f8", copy=False).tobytes()
    return np.frombuffer(hashlib.sha256(payload).digest(), dtype=np.uint8)


class FastPicker(static.FieldPicker):
    """Use the same action scorer as the static network and a separate file format."""

    def __init__(self, variant, weights, estimates):
        expected = shapes(variant)
        if weights.keys() != expected.keys():
            raise ValueError("Wrong motion policy tensors")
        extra = static.EXTRA
        w = np.asarray(weights[extra])
        if w.dtype != np.float32 or w.shape != expected[extra] or not np.isfinite(w).all():
            raise ValueError("Unexpected motion policy projection")
        # Initialize the common coordinate layers directly. The grid contains
        # 60 motion measurements. It has its own signature.
        static.base.CoordinatePicker.__init__(
            self, static.mode(VARIANTS[variant]), {k: v for k, v in weights.items() if k != extra}
        )
        self._weights[extra] = w.copy()
        self._grid = signature(estimates)
        self.fields = estimates
        self.variant = variant

    def serialize(self):
        return save(dict(self._weights, layout=layout(self.variant), estimates=self._grid))

    @classmethod
    def open(cls, path, *, variant, sha256, estimates):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different motion policy digest")
        values = load(raw)
        for name, target in (("layout", layout(variant)), ("estimates", signature(estimates))):
            actual = values.pop(name, None)
            if actual is None or actual.dtype != target.dtype or not np.array_equal(actual, target):
                raise ValueError(f"Wrong motion policy {name}")
        return cls(variant, values, estimates)
