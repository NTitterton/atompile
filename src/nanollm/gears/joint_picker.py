"""A portable designer and an adversarial tester for the two eight-assembly menus."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
from scipy.special import expit, softmax

from . import carve, joint
from . import joint_motion as jm
from . import joint_trials as trial

RULES = ("supervised", "direct", "league", "no_state", "tester", "tester_no_state")
FEATURES = (
    *(
        f"{k}_{name}"
        for k in ("driver", "follower")
        for name in ("edited", *carve.TYPES, "loss_k", "caps_500", "inertia_delta", "radius_delta")
    ),
    *jm.coordinate_inputs.MOVE_FEATURES,
    *(f"{c}_{n}" for c in jm.ta.CASES for n in jm.fe.MEASURES),
    "estimated_mean",
    "estimated_worst",
    "estimated_score",
    "estimated_pass_rate",
)
CONTEXT = jm.coordinate_inputs.REQUEST_FEATURES
SEEDS = (711, 1699, 4021)
WIDTH = 64
COMPACT = 32
HIDDEN = jm.ta.WIDTH


def role(name):
    if name not in RULES:
        raise ValueError("Unknown joint policy")
    return name.startswith("tester"), not name.endswith("no_state")


def program_features(variant, base):
    return [
        bool(variant.recipe),
        *(r in variant.recipe for r in carve.TYPES),
        (len(base.part.atoms) - len(variant.part.atoms)) / 1000,
        len(variant.caps) / 500,
        variant.part.inertia / base.part.inertia - 1,
        variant.part.radius - base.part.radius,
    ]


@lru_cache(maxsize=1)
def shape_inputs():
    banks = joint.parts_bank()
    values = np.array(
        [
            [x for m, d in zip(banks, pair, strict=True) for x in program_features(m[d], m[0])]
            for pair in jm.catalog()
        ]
    )
    arr = np.round(values, 8).astype(np.float32)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class Inputs:
    request: np.ndarray
    state: np.ndarray
    assemblies: np.ndarray

    def __post_init__(self):
        n = len(self.request)
        for x, shape in (
            (self.request, (n, len(CONTEXT))),
            (self.state, (n, HIDDEN)),
            (self.assemblies, (n, joint.N, len(FEATURES))),
        ):
            if not n or x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("Incomplete or nonfinite joint observations")

    def take(self, indices):
        return Inputs(*(x[indices] for x in (self.request, self.state, self.assemblies)))

    def arrays(self, library):
        return self.request, self.state, self.assemblies[:, joint.LIBRARIES[library]]

    def normalize(self):
        """Fit only on training prompt states. One common RMS for the centered channels."""
        center = self.state.mean(0, dtype=np.float64).astype(np.float32)
        scale = 1 / max(
            1e-6, float(np.sqrt(np.square(self.state.astype(np.float64) - center).mean()))
        )
        return center, np.array([scale], np.float32)


def observe(bank, prompts, states, moves):
    """No direct motion labels or installation errors enter the neural policy."""
    items = [jm.coordinate_inputs.parse(p) for p in prompts]
    n = len(items)
    z = bank.lookup(items, moves)
    limits = np.array([q.support for q in items])[:, None, None]
    ok = jm.fe.passed(z, limits)
    deliveries = ok * z[..., -1]
    reduced = np.stack(
        [deliveries.mean(-1), deliveries.min(-1), trial.utility(deliveries), ok.mean(-1)], -1
    )
    measurements = jm.fe.features(z, limits).reshape(n, joint.N, -1)
    positions = np.stack([q.moves(True) for q in items])[np.arange(n)[:, None], moves]
    parts = np.broadcast_to(shape_inputs(), (n, *shape_inputs().shape))
    xyz = np.concatenate([parts, positions, measurements, reduced], axis=2)
    return Inputs(
        np.stack([q.values for q in items]).astype(np.float32),
        np.asarray(states),
        xyz.astype(np.float32),
    )


def physical(candidates):
    """Choose by the estimated score among the eight first-stage proposals."""
    return candidates[:, :, FEATURES.index("estimated_score")].round(7).argmax(1)


def dimensions(name):
    tester, state = role(name)
    shapes = {
        "request.weight": (COMPACT, len(CONTEXT)),
        "request.bias": (COMPACT,),
        "combine.weight": (WIDTH, COMPACT),
        "item.weight": (WIDTH, len(FEATURES)),
        "item.bias": (WIDTH,),
        "read.weight": (COMPACT, WIDTH * (2 if tester else 1)),
        "read.bias": (COMPACT,),
        "output.weight": (4 if tester else 1, COMPACT),
    }
    if state:
        shapes["state.weight"] = (COMPACT, HIDDEN)
    if tester:
        shapes["output.bias"] = (4,)
    return shapes


def checked(keys, expected):
    if keys.keys() != expected.keys() or any(
        v.shape != expected[k] or v.dtype != np.float32 or not np.isfinite(v).all()
        for k, v in keys.items()
    ):
        raise ValueError("Different model or invalid parameters")


def forward(name, weights, arrays, center, scale):
    """Replay the linear layers in float64, without PyTorch, before averaging probabilities."""
    tester, state = role(name)
    w = {k: t.astype(np.float64) for k, t in weights.items()}
    request, h, choices = arrays
    context = request @ w["request.weight"].T + w["request.bias"]
    if state:
        context += ((h.astype(np.float64) - center) * scale) @ w["state.weight"].T
    context = np.tanh(context) @ w["combine.weight"].T
    z = choices @ w["item.weight"].T + w["item.bias"] + context[:, None, :]
    z = z * expit(z)
    if tester:
        z = np.concatenate([z.mean(1), z.max(1)], axis=1)
    u = z @ w["read.weight"].T + w["read.bias"]
    scores = (u * expit(u)) @ w["output.weight"].T
    logits = scores + w["output.bias"] if tester else scores[..., 0]
    probabilities = softmax(logits, axis=-1)
    if not np.isfinite(probabilities).all():
        raise ValueError("Unstable output")
    return probabilities


class Players:
    """One ensemble per role and one normalization fitted on 160 training prompts."""

    def __init__(self, library, weights):
        if library not in joint.LIBRARIES:
            raise ValueError("Unknown edit library")
        shapes = {
            f"{role}.{key}": (len(SEEDS), *shape)
            for role in RULES
            for key, shape in dimensions(role).items()
        }
        checked(weights, dict(**shapes, center=(HIDDEN,), scale=(1,)))
        if not 0 < weights["scale"][0] <= 1e6:
            raise ValueError("Invalid state scale")
        self.library = library
        self._weights = {k: v.copy() for k, v in weights.items()}

    @classmethod
    def stack(cls, library, normalize, by_role):
        center, scale = normalize
        tensors = dict(center=center, scale=scale)
        for name in RULES:
            fits = by_role[name]
            for k in dimensions(name):
                tensors[f"{name}.{k}"] = np.stack([w[k] for w in fits])
        return cls(library, tensors)

    @staticmethod
    def identity(library):
        prefix = bytes([1, tuple(joint.LIBRARIES).index(library)])
        return np.frombuffer(prefix + bytes.fromhex(joint.PIN + joint.MENU_PIN), dtype=np.uint8)

    def serialize(self):
        return save(
            dict(self._weights, layout=self.identity(self.library), seeds=np.array(SEEDS, np.int32))
        )

    @classmethod
    def open(cls, path, *, library, sha256):
        f = Path(path)
        if f.stat().st_size > 16_000_000:
            raise ValueError("Unexpected model size")
        raw = f.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different joint policy digest")
        payload = load(raw)
        for key, expected in (
            ("layout", cls.identity(library)),
            ("seeds", np.array(SEEDS, np.int32)),
        ):
            observed = payload.pop(key, None)
            if (
                observed is None
                or observed.dtype != expected.dtype
                or not np.array_equal(observed, expected)
            ):
                raise ValueError(f"Different joint policy {key}")
        return cls(library, payload)

    def predict(self, observations, *, policy="league", seed=None):
        """One row per request. Eight designer options or four tester conditions."""
        model = dimensions(policy)
        if seed is not None and (type(seed) is not int or seed not in SEEDS):
            raise ValueError("No fit for that seed")
        subset = range(len(SEEDS)) if seed is None else [SEEDS.index(seed)]
        arrays = observations.arrays(self.library)
        w = self._weights
        return np.mean(
            [
                forward(
                    policy,
                    {k: w[f"{policy}.{k}"][i] for k in model},
                    arrays,
                    w["center"],
                    w["scale"],
                )
                for i in subset
            ],
            axis=0,
        )

    def choose(self, observations, **kwargs):
        """Return the global program number, or a stress index for a tester."""
        tester, _ = role(kwargs.get("policy", "league"))
        choice = self.predict(observations, **kwargs).round(10).argmax(1)
        return choice if tester else np.asarray(joint.LIBRARIES[self.library])[choice]
