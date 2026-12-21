"""Compare the 75 legal placements using a trained coordinate network, without Torch."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
from scipy.special import expit

from . import coordinate_inputs as coords
from . import turn_arrays as ta

SEEDS = (617, 1279, 8029)
MODES = ("geometry", "spatial", "index")


def shapes(mode):
    if mode not in MODES:
        raise ValueError("Unknown coordinate policy")
    sizes = {
        "common.weight": (64, len(coords.REQUEST_FEATURES)),
        "common.bias": (64,),
        "candidate.weight": (64, len(coords.MOVE_FEATURES)),
        "score.1.weight": (32, 64),
        "score.1.bias": (32,),
        "score.3.weight": (1, 32),
    }
    if mode != "geometry":
        sizes.update({"center": (ta.WIDTH,), "scale": (1,), "state.weight": (64, ta.WIDTH)})
    return {k: (len(SEEDS), *v) for k, v in sizes.items()}


@dataclass(frozen=True)
class Choice:
    index: int
    code: str
    span_angstrom: float
    axial_angstrom: float
    tooth_offset: int
    probabilities: tuple[float, ...]


def silu(x):
    return expit(x) * x


class CoordinatePicker:
    """Score positions relative to the requested rotor sizes, or their index control."""

    def __init__(self, mode, weights):
        expected = shapes(mode)
        if set(weights) != set(expected):
            raise ValueError("Wrong architecture")
        self.mode = mode
        self._weights = {}
        for k, shape in expected.items():
            t = np.asarray(weights[k])
            if t.dtype != np.float32 or t.shape != shape or not np.isfinite(t).all():
                raise ValueError("Invalid policy tensor " + k)
            if k in ("center", "scale") and not np.all(t == t[0]):
                raise ValueError("All seeds need a common normalizer")
            if k == "scale" and not np.all((t > 0) & (t <= 1e6)):
                raise ValueError("Invalid scaling")
            self._weights[k] = t.copy()

    def serialize(self):
        return save(
            dict(self._weights, layout=np.array([1, MODES.index(self.mode), *SEEDS], np.int32))
        )

    @classmethod
    def open(cls, path, *, mode, sha256):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different coordinate policy digest")
        tensors = load(raw)
        spec = tensors.pop("layout", None)
        if (
            mode not in MODES
            or spec is None
            or spec.dtype != np.int32
            or not np.array_equal(spec, [1, MODES.index(mode), *SEEDS])
        ):
            raise ValueError("Wrong coordinate policy variant or seed order")
        return cls(mode, tensors)

    def _scores(self, items, hidden):
        context = np.stack([q.values for q in items])
        moves = np.stack([q.moves(self.mode != "index") for q in items])
        w = self._weights
        total = np.zeros((len(items), ta.N), np.float64)
        for i in range(len(SEEDS)):
            h = context @ w["common.weight"][i].T + w["common.bias"][i]
            if hidden is not None:
                h += ((hidden - w["center"][i]) * w["scale"][i]) @ w["state.weight"][i].T
            z = h[:, None, :] + moves @ w["candidate.weight"][i].T
            later = silu(z) @ w["score.1.weight"][i].T + w["score.1.bias"][i]
            logits = (silu(later) @ w["score.3.weight"][i].T).squeeze(-1)
            values = np.exp(logits - logits.max(axis=-1, keepdims=True))
            total += values / values.sum(axis=-1, keepdims=True)
        probability = total / len(SEEDS)
        if not np.isfinite(probability).all() or not np.allclose(
            probability.sum(-1), 1, rtol=0, atol=2e-6
        ):
            raise ValueError("Invalid placement probability")
        return probability

    def predict(self, prompts, *, hidden=None):
        """One distribution per request. Values are action probabilities, not pass rates."""
        if not len(prompts) or isinstance(prompts, (str, bytes)):
            raise ValueError("Provide a nonempty sequence of printed requests")
        if (self.mode != "geometry") != (hidden is not None):
            raise ValueError("Wrong input mode for this policy")
        if hidden is not None:
            hidden = np.asarray(hidden)
            ta.signature(hidden)
            if hidden.shape[0] != len(prompts):
                raise ValueError("Expected one hidden state per prompt")
        batches = []
        for i in range(0, len(prompts), 96):
            rows = [coords.parse(p) for p in prompts[i : i + 96]]
            batch = hidden[i : i + 96] if hidden is not None else None
            batches.append(self._scores(rows, batch))
        return np.concatenate(batches, axis=0)

    def choose(self, prompt, *, hidden=None):
        if hidden is not None and np.shape(hidden) != (ta.WIDTH,):
            raise ValueError("Expected one final prompt vector")
        states = None if hidden is None else np.asarray(hidden)[None, :]
        p = self.predict([prompt], hidden=states)[0]
        idx = int(np.argmax(p.round(10)))
        span, axial, clock = coords.parse(prompt).poses[idx]
        return Choice(
            idx, ta.CODES[idx], float(span), float(axial), int(clock), tuple(map(float, p))
        )

    def act(self, view):
        if not np.array_equal(view["action_mask"], np.ones(ta.N)) or not np.array_equal(
            view["codes"], np.asarray(ta.CODES, dtype=np.int16)[:, None]
        ):
            raise ValueError("Expected the full live placement menu")
        prompt = view["observation"].tobytes().rstrip(b"\x00").decode("utf8")
        return self.choose(
            prompt, hidden=view.get("hidden") if self.mode != "geometry" else None
        ).index
