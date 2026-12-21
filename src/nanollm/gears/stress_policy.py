"""Load a learned tester and choose a challenge without the training framework."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
from scipy.special import softmax

from . import coordinate_inputs as coords
from . import turn_arrays as ta
from .coordinate_picker import SEEDS, silu

ARMS = ("global", "conditional")
SIZES = {"short": 36, "full": 4}


def shapes(arm, n):
    if arm not in ARMS or n not in SIZES.values():
        raise ValueError("Unknown learned tester or feedback horizon")
    inputs = len(coords.REQUEST_FEATURES) + len(coords.MOVE_FEATURES)
    layers = (
        {
            "network.0.weight": (64, inputs),
            "network.0.bias": (64,),
            "network.2.weight": (32, 64),
            "network.2.bias": (32,),
            "network.4.weight": (n, 32),
            "network.4.bias": (n,),
        }
        if arm == "conditional"
        else {"logits": (n,)}
    )
    return {k: (len(SEEDS), *dim) for k, dim in layers.items()}


def layout(arm, n):
    return np.array([1, ARMS.index(arm), n, *SEEDS], np.int32)


class StressPolicy:
    """An ensemble of three distributions over tests for a given mounting."""

    def __init__(self, arm, n, weights):
        dims = shapes(arm, n)
        if weights.keys() != dims.keys():
            raise ValueError("Unexpected layers in the disturbance policy")
        self.size = n
        self.arm = arm
        self._weights = {}
        for key, shape in dims.items():
            x = np.asarray(weights[key])
            if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
                raise ValueError("Invalid tester tensor " + key)
            self._weights[key] = x.copy()

    def serialize(self):
        return save(dict(self._weights, layout=layout(self.arm, self.size)))

    @classmethod
    def open(cls, path, *, arm, n, sha256):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different tester weight digest")
        tensors = load(raw)
        info = tensors.pop("layout", None)
        if info is None or info.dtype != np.int32 or not np.array_equal(info, layout(arm, n)):
            raise ValueError("Unexpected tester, horizon or seed order")
        return cls(arm, n, tensors)

    def probabilities(self, request, proposal):
        """Return one distribution per row. All features are visible before testing."""
        request, proposal = map(np.asarray, (request, proposal))
        if (
            request.ndim != 2
            or not len(request)
            or request.shape[1] != len(coords.REQUEST_FEATURES)
            or proposal.shape != (len(request), len(coords.MOVE_FEATURES))
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (request, proposal))
        ):
            raise ValueError("Expected paired request and placement features")
        out = np.zeros((len(request), self.size), np.float64)
        values = np.concatenate([request, proposal], -1)
        for i in range(len(SEEDS)):
            if self.arm == "conditional":
                h = values
                for layer in ("network.0", "network.2", "network.4"):
                    h = (
                        h @ self._weights[layer + ".weight"][i].T
                        + self._weights[layer + ".bias"][i]
                    )
                    if layer != "network.4":
                        h = silu(h)
            else:
                h = self._weights["logits"][i]
            out += softmax(h.astype(np.float64), axis=-1)
        if not np.isfinite(out).all():
            raise ValueError("Invalid tester scores")
        return out / out.sum(axis=-1, keepdims=True)

    def predict(self, prompts, codes):
        if (
            isinstance(prompts, (str, bytes))
            or isinstance(codes, (str, bytes))
            or (
                not len(prompts)
                or len(prompts) != len(codes)
                or any(c not in ta.CODES for c in codes)
            )
        ):
            raise ValueError("Need one legal three-digit proposal per request")
        requests, moves = coords.batch(prompts, True)
        return self.probabilities(
            requests, moves[np.arange(len(prompts)), [ta.CODES.index(c) for c in codes]]
        )

    def act(self, view, rng):
        """Sample as in training, using an independent opponent generator."""
        if not np.array_equal(view["action_mask"], np.ones(self.size)) or not np.array_equal(
            view["codes"], np.arange(self.size)[:, None]
        ):
            raise ValueError("Expected a live tester with the matching condition order")
        p = self.probabilities(view["request"][None, :], view["proposal"][None, :])[0]
        return int(rng.choice(self.size, p=p))
