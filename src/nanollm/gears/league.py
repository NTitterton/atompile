"""Finite self-play over tooth edits and mounting geometry, independent of the LM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .carve import PLAN, TYPES


def encoding(codes):
    """One parameter per program plus shared effects for the ten surface rows."""
    components = np.asarray([[kind in PLAN[i] for kind in TYPES] for i in codes], dtype=float)
    centered = components - components.mean(axis=0)
    return np.hstack((np.eye(len(codes)), 0.5 * centered))


def softmax(scores):
    z = np.exp(scores - scores.max())
    return z / z.sum()


@dataclass
class Distribution:
    features: np.ndarray
    parameters: np.ndarray
    momentum: np.ndarray
    variance: np.ndarray

    @classmethod
    def new(cls, features):
        return cls(features, *(np.zeros(features.shape[1]) for _ in range(3)))

    def policy(self, floor):
        raw = softmax(self.features @ self.parameters)
        return raw, (1 - floor) * raw + floor / len(raw)

    def gradient(self, index, reward, uniform, entropy):
        """Likelihood gradient through the uniform exploration mixture."""
        raw, p = self.policy(uniform)
        gains = reward * (1 - uniform) * raw[index] / p[index]
        change = np.bincount(index, weights=gains, minlength=len(p)) / len(index)
        # Derivative of entropy of the actual policy, before multiplying by features.
        change -= entropy * (1 - uniform) * raw * (np.log(p) + 1)
        return self.features.T @ (change - raw * change.sum())

    def update(self, gradient, step, rate):
        self.momentum[:] = 0.9 * self.momentum + 0.1 * gradient
        self.variance[:] = 0.99 * self.variance + 0.01 * gradient**2
        m = self.momentum / (1 - 0.9**step)
        v = self.variance / (1 - 0.99**step)
        self.parameters[:] += rate * m / (np.sqrt(v) + 1e-6)
        if not np.isfinite(self.parameters).all():
            raise RuntimeError("Invalid policy")


def neighboring(n):
    v = np.arange(n)
    gaussian = np.exp(-0.5 * ((v[:, None] - v[None, :]) / 1.1) ** 2)
    return np.hstack((np.eye(n), gaussian * 0.4))


def duel(score):
    values = np.asarray(score, dtype=float)
    if len(values) % 2 or not np.isfinite(values).all() or np.abs(values).max() > 1:
        raise ValueError("Expected complete bounded games")
    delta = values - values.reshape(-1, 2)[:, ::-1].flatten()
    return 0.5 * (np.sign(delta) + np.tanh(3 * delta))


def utility(metrics):
    """Keep failed and unseated candidates in the expectation."""
    scores = [m["utility"] for m in metrics]
    if not scores:
        raise ValueError("Empty challenge set")
    return float(0.25 * scores[0] + 0.25 * np.mean(scores) + 0.50 * min(scores))


class Policy:
    def __init__(self, cfg, codes, arm):
        if arm not in cfg["arms"]:
            raise ValueError("Unknown search arm")
        self.train = cfg["training"]
        self.learn = arm.endswith("_league")
        buttons = sorted(codes) if arm.startswith("trim_") else [0]
        if not buttons or buttons[0] != 0:
            raise ValueError("Requires stock geometry")
        self.moves = [
            buttons,
            buttons,
            list(cfg["span"]),
            list(cfg["axial"]),
            list(range(cfg["registrations"])),
        ]
        self.models = [
            Distribution.new(encoding(buttons)),
            Distribution.new(encoding(buttons)),
            Distribution.new(neighboring(len(cfg["span"]))),
            Distribution.new(neighboring(len(cfg["axial"]))),
            Distribution.new(np.eye(cfg["registrations"])),
        ]

    def probabilities(self):
        return [model.policy(self.train["uniform"])[1] for model in self.models]

    def propose(self, seed, epoch):
        # Identical uniform draws across arms, including unused coordinates.
        rng = np.random.default_rng([seed, epoch, 101])
        draws = rng.random((5, self.train["matches"] * 2))
        index = np.stack(
            [
                np.searchsorted(p.cumsum(), u)
                for p, u in zip(self.probabilities(), draws, strict=True)
            ]
        )
        programs = [[a[j] for a, j in zip(self.moves, col, strict=True)] for col in index.T]
        return programs, index

    def feedback(self, index, scores, step):
        reward = duel(scores)
        if len(reward) != index.shape[1]:
            raise ValueError("Wrong number of match results")
        if self.learn:
            for model, idx in zip(self.models, index, strict=True):
                g = model.gradient(idx, reward, self.train["uniform"], self.train["entropy"])
                model.update(g, step, self.train["rate"])
        return reward


def challenge(rng, *, index, stage):
    """Independently randomize start, mount, duty and contact length."""
    starts = {
        "training": (0, 2, 4, 6),
        "qualification": (0, 2, 4, 6),
        "selection": (0, 2, 4, 6),
        "evaluation": (1, 3, 5, 7),
    }
    # The first test condition remains nominal except for the reserved tooth.
    if index == 0:
        return {"start": 5} if stage == "evaluation" else {"start": 0}
    trial = dict(
        start=int(rng.choice(starts[stage])),
        span_delta=round(float(rng.uniform(-0.23, 0.23)), 6),
        axial_delta=round(float(rng.uniform(-0.92, 0.92)), 6),
    )
    if index % 3 == 1:
        return trial
    return dict(
        **trial,
        load_pn_nm=int(rng.choice([810, 810, 1350, -810])),
        pitch_ps=int(rng.choice([18, 27, 36, 45, 54])),
        scale=round(float(rng.uniform(0.99, 1.01)), 6),
        cold=bool(rng.random() < 0.35),
    )


def challenges(config, stage, *, seed=None, epoch=None):
    if stage == "training":
        rng = np.random.default_rng([seed, epoch, 103])
        return [
            [challenge(rng, index=i, stage=stage) for i in range(3)]
            for _ in range(config["training"]["matches"])
        ]
    rng = np.random.default_rng(config[stage]["seed"])
    return [challenge(rng, index=i, stage=stage) for i in range(config[stage]["cases"])]


def summarize(metrics):
    clean = [r["delivery_fraction"] for r in metrics if r["accurate"]]
    return dict(
        utility=utility(metrics),
        admissible=sum(r["admissible"] for r in metrics),
        completed=sum(r["status"] == "completed" for r in metrics),
        count=len(metrics),
        delivery_if_accurate=float(np.mean(clean)) if clean else None,
        delivery_count=len(clean),
        delivered_with_pass_credit=float(
            np.mean([r["delivery_fraction"] if r["admissible"] else 0.0 for r in metrics])
        ),
        mean_utility=float(np.mean([r["utility"] for r in metrics])),
        worst_utility=min(r["utility"] for r in metrics),
    )
