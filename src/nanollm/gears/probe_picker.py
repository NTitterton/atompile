"""Evaluate adaptive or fixed five-probe searches from public information without Torch."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
from scipy.special import softmax

from . import coordinate_inputs as coords
from . import probe_game as pg
from . import turn_arrays as ta
from .coordinate_picker import silu

WIDTH = 32


def shapes(mode):
    if mode not in pg.MODES:
        raise ValueError("Unrecognized designer")
    w = WIDTH
    m = len(coords.MOVE_FEATURES)
    spec = {
        "request.weight": (w, len(coords.REQUEST_FEATURES)),
        "request.bias": (w,),
        "move.weight": (w, m),
        "separation.weight": (w, 2 * m),
    }
    for name in ("observe", "accept"):
        spec[name + ".weight"] = (w, pg.WIDTH)
        spec[name + ".bias"] = (w,)
    for name in ("query", "keep"):
        spec[name + ".1.weight"] = (w, w)
        spec[name + ".1.bias"] = (w,)
        spec[name + ".3.weight"] = (1, w)
    if mode == "joint":
        spec.update({"language.weight": (w, ta.WIDTH), "center": (ta.WIDTH,), "rms": (1,)})
    return spec


@dataclass(frozen=True)
class Search:
    attempts: np.ndarray
    choice: np.ndarray
    probabilities: tuple

    @property
    def submitted(self):
        return self.attempts[np.arange(len(self.attempts)), self.choice]


class Searcher:
    """The same interface works for one seed or a three-seed ensemble."""

    def __init__(self, mode, weights):
        expected = shapes(mode)
        if set(weights) != set(expected):
            raise ValueError("Different model fields")
        n = len(pg.SEEDS)
        self.mode = mode
        self._weights = {k: np.asarray(v).copy() for k, v in weights.items()}
        for name, a in self._weights.items():
            if a.shape != (n, *expected[name]) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Wrong array for {name}")
            if name in ("center", "rms") and not np.all(a == a[:1]):
                raise ValueError("All seeds use the same normalization")
            if name == "rms" and not 0 < a.min() <= 1e6:
                raise ValueError("Invalid scale")
            a.flags.writeable = False
        self._arrays = [
            {k: x[i].astype(np.float64) for k, x in self._weights.items()} for i in range(n)
        ]

    @classmethod
    def open(cls, path, *, mode, sha256):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Unexpected designer file")
        return cls.decode(raw, mode)

    @classmethod
    def decode(cls, raw, mode):
        weights = load(raw)
        code = weights.pop("layout", None)
        if not np.array_equal(code, [1, pg.MODES.index(mode), *pg.SEEDS]):
            raise ValueError("Wrong seed order or mode")
        return cls(mode, weights)

    def serialize(self):
        return save(
            dict(
                self._weights, layout=np.array([1, pg.MODES.index(self.mode), *pg.SEEDS], np.int32)
            )
        )

    def start(self, context, moves, hidden=None, *, seed=None):
        if (self.mode == "joint") != (hidden is not None):
            raise ValueError("The joint player alone needs GPT-OSS states")
        weights = self._arrays
        if seed is not None:
            weights = [weights[pg.SEEDS.index(seed)]]
        return History(weights, context, moves, hidden)

    def search(self, x, *, fixed=False, seed=None):
        state = self.start(
            x.request, x.moves, x.hidden if self.mode == "joint" else None, seed=seed
        )
        ids = np.arange(len(x))
        saved = []
        opening = None
        for i in range(pg.CALLS):
            if fixed:
                if opening is None:
                    opening = state.query()
                    order = np.argsort(-opening.round(8), axis=1, kind="stable")
                action = order[:, i]
            else:
                p = state.query()
                saved.append(p)
                action = p.round(8).argmax(-1)
            state.add(action, x.signals[ids, action])
        prob = state.keep()
        return Search(
            np.stack(state.indices, axis=1),
            prob.round(8).argmax(-1),
            (*([opening] if fixed else saved), prob),
        )

    def act(self, view, *, seed=None):
        """Play one decision from a ProbeDuel view, without access to the simulator bank."""
        n = pg.CALLS - int(view["remaining"])
        hist = view["attempts"]
        old = hist[:n].tolist()
        if (
            not 0 <= n <= pg.CALLS
            or hist.shape != (pg.CALLS,)
            or not np.array_equal(pg.mask(old), view["action_mask"])
            or np.any(hist[n:] != -1)
            or view["readings"][n:].any()
        ):
            raise ValueError("Malformed history or mask")
        h = view.get("hidden")
        if self.mode == "joint" and h is None:
            raise ValueError("Missing language state")
        s = self.start(
            view["request"][None],
            view["moves"][None],
            h[None] if self.mode == "joint" else None,
            seed=seed,
        )
        for i, k in enumerate(old):
            s.add(np.array([k]), view["readings"][i][None])
        return (
            old[int(s.keep()[0].round(8).argmax())]
            if n == pg.CALLS
            else int(s.query()[0].round(8).argmax())
        )


def linear(w, key, x):
    return x @ w[key + ".weight"].T + w.get(key + ".bias", 0)


def score(w, key, x):
    y = silu(linear(w, key + ".1", silu(x)))
    return linear(w, key + ".3", y).squeeze(-1)


class History:
    """Incremental state for one or more independent briefs, with no stored answers."""

    def __init__(self, weights, context, moves, hidden):
        n = len(context)
        if (
            not n
            or context.shape != (n, len(coords.REQUEST_FEATURES))
            or moves.shape != (n, ta.N, len(coords.MOVE_FEATURES))
            or not np.isfinite(context).all()
            or not np.isfinite(moves).all()
            or (
                hidden is not None
                and (hidden.shape != (n, ta.WIDTH) or not np.isfinite(hidden).all())
            )
        ):
            raise ValueError("Bad geometry or prompt state")
        self.moves = moves.astype(np.float64)
        self.weights = weights
        self.base = []
        self.totals = []
        self.indices = []
        self.samples = []
        self.seen = np.zeros((n, ta.N), bool)
        self.rows = np.arange(n)
        for w in weights:
            common = linear(w, "request", context)
            if hidden is not None:
                common += linear(w, "language", (hidden - w["center"]) / w["rms"])
            z = linear(w, "move", self.moves) + common[:, None, :]
            self.base.append(z)
            self.totals.append(np.zeros_like(z))

    def query(self):
        n = len(self.indices)
        if n >= pg.CALLS:
            raise ValueError("Simulation budget exhausted")
        p = 0.0
        for w, base, total in zip(self.weights, self.base, self.totals, strict=True):
            values = score(w, "query", base + total / max(1, n))
            values[self.seen] = -np.inf
            p = p + softmax(values, axis=1)
        return p / len(self.weights)

    def add(self, actions, signal):
        n = len(self.indices)
        if (
            n >= pg.CALLS
            or actions.shape != self.rows.shape
            or actions.dtype.kind not in "iu"
            or (actions < 0).any()
            or (actions >= ta.N).any()
            or self.seen[self.rows, actions].any()
            or signal.shape != (len(self.rows), pg.WIDTH)
            or not np.isfinite(signal).all()
            or np.max(abs(signal)) > 1.011
        ):
            raise ValueError("Expected distinct legal probes and one set of readings per request")
        signal = signal.astype(np.float64)
        self.indices.append(actions.copy())
        self.samples.append(signal)
        self.seen[self.rows, actions] = True
        if n + 1 < pg.CALLS:
            delta = self.moves - self.moves[self.rows, actions][:, None, :]
            rel = np.concatenate([delta, np.abs(delta)], axis=2)
            for w, tot in zip(self.weights, self.totals, strict=True):
                tot += silu(linear(w, "separation", rel) + linear(w, "observe", signal)[:, None, :])

    def keep(self):
        if len(self.indices) != pg.CALLS:
            raise ValueError("Need exactly five measured moves")
        a = np.stack(self.indices, axis=1)
        obs = np.stack(self.samples, axis=1)
        p = 0.0
        for w, base in zip(self.weights, self.base, strict=True):
            z = base[self.rows[:, None], a] + linear(w, "accept", obs)
            p = p + softmax(score(w, "keep", z), axis=1)
        return p / len(self.weights)
