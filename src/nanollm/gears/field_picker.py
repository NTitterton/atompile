"""Score the menu on CPU with the unloaded contact grid used during training."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
from scipy.special import log_softmax

from . import contact_fields as cf
from . import coordinate_picker as base
from . import turn_arrays as ta

VARIANTS = ("field", "mean", "contact")
SEEDS = base.SEEDS
EXTRA = "field.weight"


def mode(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown contact policy")
    return "geometry" if variant == "contact" else "spatial"


def shapes(variant):
    return {**base.shapes(mode(variant)), EXTRA: (len(SEEDS), 64, cf.WIDTH)}


def layout(variant):
    return np.array([1, VARIANTS.index(variant), *SEEDS], np.int32)


def grid_id(fields):
    if not isinstance(fields, cf.Fields):
        raise ValueError("Expected a contact field grid")
    raw = fields.data.astype("<i4", copy=False).tobytes()
    return np.frombuffer(hashlib.sha256(raw).digest(), dtype=np.uint8)


class FieldPicker(base.CoordinatePicker):
    """Choose with per-position contacts, a per-pair control, or contacts without GPT-OSS."""

    def __init__(self, variant, weights, fields):
        dims = shapes(variant)
        if weights.keys() != dims.keys():
            raise ValueError("Wrong contact policy architecture")
        super().__init__(mode(variant), {k: w for k, w in weights.items() if k != EXTRA})
        projection = np.asarray(weights[EXTRA])
        if (
            projection.shape != dims[EXTRA]
            or projection.dtype != np.float32
            or not np.isfinite(projection).all()
        ):
            raise ValueError("Invalid contact projection")
        self._weights[EXTRA] = projection.copy()
        self.variant = variant
        self._grid = grid_id(fields)
        self.fields = fields

    def serialize(self):
        return save(dict(self._weights, layout=layout(self.variant), grid=self._grid))

    @classmethod
    def open(cls, path, *, variant, sha256, fields):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different contact policy digest")
        tensors = load(raw)
        for key, expected in (("layout", layout(variant)), ("grid", grid_id(fields))):
            x = tensors.pop(key, None)
            if x is None or x.dtype != expected.dtype or not np.array_equal(x, expected):
                raise ValueError("Wrong contact policy " + key)
        return cls(variant, tensors, fields)

    def _scores(self, items, hidden):
        context = np.stack([q.values for q in items])
        # Match the training implementation's row-major linear layers and log-softmax.
        # Tiny changes in the sum order can matter for almost equally ranked actions.
        n = len(items) * ta.N
        moves = np.stack([q.moves(True) for q in items]).reshape(n, -1)
        observations = self.fields.inputs(items, centroid=self.variant == "mean").reshape(n, -1)
        w = self._weights
        total = np.zeros((len(items), ta.N), np.float64)
        for i in range(len(SEEDS)):
            h = context @ w["common.weight"][i].T + w["common.bias"][i]
            if hidden is not None:
                h += ((hidden - w["center"][i]) * w["scale"][i]) @ w["state.weight"][i].T
            poses = (moves @ w["candidate.weight"][i].T).reshape(len(items), ta.N, -1)
            z = (h[:, None, :] + poses).reshape(n, -1) + observations @ w[EXTRA][i].T
            mid = base.silu(z) @ w["score.1.weight"][i].T + w["score.1.bias"][i]
            logits = (base.silu(mid) @ w["score.3.weight"][i].T).reshape(len(items), ta.N)
            total += np.exp(log_softmax(logits, axis=-1))
        mean = total / len(SEEDS)
        if not np.isfinite(mean).all() or not np.allclose(mean.sum(-1), 1, rtol=0, atol=2e-6):
            raise ValueError("Invalid placement probability")
        return mean
