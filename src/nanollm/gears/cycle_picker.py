"""Run three frozen full-cycle readouts on the five proposal inputs only."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from atompile.tasks import fingerprint
from nanollm.drive_game import ACTIONS

from .cycle_game import COUNT, ProposalSet
from .screen import COLUMNS, vector

SEEDS = (617, 1279, 8029)
WIDTH = 2880
CLIP = 6.0
ANCHOR = 6.0
RANK = 16
HIDDEN = 48
BRANCHES = ("screen", "joint")


def shapes(branch):
    if branch not in BRANCHES:
        raise ValueError("Choose screen or joint")
    d = len(COLUMNS) + (2 if branch == "joint" else 0)
    base = {
        "base": (len(COLUMNS),),
        "feature_norm.center": (d,),
        "feature_norm.scale": (d,),
        "network.0.weight": (HIDDEN, d),
        "network.0.bias": (HIDDEN,),
        "network.2.weight": (1, HIDDEN),
    }
    if branch == "joint":
        base.update(
            {
                "state_norm.center": (WIDTH,),
                "state_norm.scale": (WIDTH,),
                "state_model.0.weight": (RANK, WIDTH),
                "state_model.1.weight": (len(ACTIONS), RANK),
            }
        )
    return {k: (len(SEEDS), *dims) for k, dims in base.items()}


@dataclass(frozen=True)
class Choice:
    index: int
    code: str
    probabilities: tuple[float, ...]
    members: tuple[tuple[float, ...], ...]


class CyclePicker:
    """A short-test policy, optionally using a frozen GPT-OSS prompt state as well."""

    def __init__(self, branch, weights):
        expected = shapes(branch)
        if set(weights) != set(expected):
            raise ValueError("Different architecture")
        self.branch = branch
        self._weights = {}
        for key, shape in expected.items():
            x = np.asarray(weights[key])
            if x.dtype != np.float64 or x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid parameters for {key}")
            if key.endswith(".scale") and (x < 1e-6).any():
                raise ValueError("Bad normalization")
            if (key == "base" or "_norm." in key) and not np.all(x == x[0]):
                raise ValueError("The seeds should share their normalizers and initial predictor")
            self._weights[key] = x.copy()
            self._weights[key].flags.writeable = False

    @classmethod
    def open(cls, path, *, branch, sha256):
        """Pass a trusted hash from the export receipt. No Python objects are deserialized."""
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Different cycle policy")
        return cls(branch, load(raw))

    def _normalize(self, kind, x):
        w = self._weights
        mu = w[kind + "_norm.center"][0]
        scale = w[kind + "_norm.scale"][0]
        return np.clip((x - mu) / scale, -CLIP, CLIP)

    def choose(self, proposals: ProposalSet, *, hidden=None):
        if not isinstance(proposals, ProposalSet):
            raise TypeError("Use the public five-proposal view")
        return self._pick(
            proposals.codes, np.asarray(proposals.short, dtype=float), proposals.logp, hidden
        )

    def choose_screen(self, codes, observations):
        """Select five-call results when no language-model probabilities are available."""
        actions = tuple(codes)
        if (
            self.branch != "screen"
            or len(actions) != COUNT
            or len(set(actions)) != COUNT
            or not set(actions) <= set(ACTIONS)
            or set(actions) != observations.keys()
        ):
            raise ValueError("Expected a screen policy and five different measured placements")
        short = np.stack([vector(observations[c]) for c in actions])
        if not np.isfinite(short).all():
            raise ValueError("Invalid short measurements")
        return self._pick(actions, short, None, None)

    def _pick(self, codes, short, logp, hidden):
        w = self._weights
        with np.errstate(invalid="raise", over="raise", under="ignore"):
            scores = ANCHOR * (short @ w["base"][0])
            features = short
            if self.branch == "joint":
                h = np.asarray(hidden, dtype=float)
                if h.shape != (WIDTH,) or not np.isfinite(h).all():
                    raise ValueError("Pass one final GPT-OSS state from this exact request")
                state = self._normalize("state", h)
                ids = [ACTIONS.index(code) for code in codes]
                z = w["state_model.0.weight"] @ state
                scores = scores + np.einsum("ncr,nr->nc", w["state_model.1.weight"][:, ids], z)
                rel = np.asarray(logp) - logp[0]
                features = np.column_stack([short, np.arange(COUNT), rel])
            elif hidden is not None:
                raise ValueError("The screen policy only takes the short measurements")
            x = self._normalize("feature", features)
            a = x @ w["network.0.weight"].swapaxes(-1, -2) + w["network.0.bias"][:, None, :]
            scores = scores + np.einsum("nch,nh->nc", np.tanh(a), w["network.2.weight"][:, 0])
            numer = np.exp(scores - scores.max(axis=1, keepdims=True))
            members = numer / numer.sum(axis=1, keepdims=True)
        if not np.isfinite(members).all():
            raise ValueError("Invalid choice probabilities")
        prob = members.mean(axis=0)
        index = int(np.argmax(np.round(prob, 10)))
        return Choice(
            index, codes[index], tuple(prob.tolist()), tuple(map(tuple, members.tolist()))
        )

    def act(self, view, *, hidden=None):
        """Return a zero-based action for one player at the start of a CycleDuel."""
        if (
            view["remaining"] != 1
            or not np.array_equal(view["action_mask"], np.ones(COUNT))
            or np.shape(view["codes"]) != (COUNT, 1)
        ):
            raise ValueError("Reset before asking for an action")
        text = view["observation"].tobytes().rstrip(b"\0").decode("utf-8")
        choices = ProposalSet(
            fingerprint(text),
            text,
            tuple(f"{v:03d}" for v in view["codes"][:, 0]),
            tuple(view["logp"]),
            tuple(map(tuple, view["short"])),
        )
        return self.choose(choices, hidden=hidden).index
