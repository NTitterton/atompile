"""Pick a placement from proposed actions using only short motion measurements."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from nanollm.posttrain.arena import Payoffs
from nanollm.posttrain.moving_arena import CENTER, MovingBrief

from .kinetic import OFFSETS, Motions, assess

DX, _, DL, DT = OFFSETS
GROUPS = {
    "all": np.ones_like(DX, dtype=bool),
    "nominal": np.arange(DX.size) == CENTER,
    "closer": DX < 0,
    "wider": DX > 0,
    "overload": DL > 0,
    "alternate_speed": DT > 0,
}
METRICS = ("passed", "delivered", "completed", "reaction", "ratio", "phase", "gap", "utility")
COLUMNS = tuple(f"{group}_{m}" for group in GROUPS for m in METRICS) + ("minimum", "league")


def measurements(brief: MovingBrief, proposals, motions: Motions):
    """One row per distinct proposal in order. Use the same 36 stresses as self-play."""
    actions = tuple(dict.fromkeys(proposals))
    if not actions or brief.mesh != motions.mesh:
        raise ValueError("Need proposals and matching gear observations")
    points = np.array([brief.point(c) for c in actions])
    obs = motions.stress(points, brief.load, brief.pitch)
    scores, ok, _ = assess(obs, brief.support, brief.goal)
    payoffs = Payoffs(actions, scores, ok, CENTER, 0)

    def bound(values, upper, missing):
        return np.clip(np.where(np.isfinite(values), values, missing), 0, upper)

    readings = np.stack(
        (
            ok,
            np.where(ok, obs["delivery_fraction"], 0),
            obs["state"] == 0,
            bound(obs["peak_reaction_nn"] / brief.support, 3, 3),
            bound(np.abs(1 - obs["ratio_fraction"]), 0.15, 0.15),
            bound(obs["peak_phase_teeth"], 0.90, 0.90),
            bound(obs["min_r_over_sigma"], 1.5, 0),
            scores,
        ),
        axis=2,
    )
    entries = [readings[:, mask].mean(axis=1) for mask in GROUPS.values()]
    data = np.column_stack((*entries, scores.min(axis=1), payoffs.robust))
    if not np.isfinite(data).all() or data.shape != (len(actions), len(COLUMNS)):
        raise ValueError("Invalid short motion summaries")
    return {
        code: dict(zip(COLUMNS, row.tolist(), strict=True))
        for code, row in zip(actions, data, strict=True)
    }


def vector(row):
    if row.keys() != set(COLUMNS):
        raise ValueError("Expected the short feature columns only")
    return np.array([row[k] for k in COLUMNS], dtype=float)


@dataclass(frozen=True)
class Ranker:
    """Linear score. Only the difference between two designs has meaning."""

    weights: tuple[float, ...]

    def __post_init__(self):
        if np.shape(self.weights) != (len(COLUMNS),) or not np.isfinite(self.weights).all():
            raise ValueError("Bad weights")

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(vector(data).tolist()))

    def as_dict(self):
        return dict(zip(COLUMNS, self.weights, strict=True))

    def score(self, row):
        features = vector(row)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite feature")
        value = float(features @ self.weights)
        if not np.isfinite(value):
            raise ValueError("Nonfinite score")
        return value

    def choose(self, proposals, rows):
        """Keep duplicates only as votes. Dict order need not match proposal order."""
        counts = Counter(proposals)
        if not counts or set(counts) != rows.keys():
            raise ValueError("Missing or surplus design")
        learned = {k: self.score(v) for k, v in rows.items()}

        def best(f):
            return max(counts, key=lambda c: round(f(c), 10))

        return dict(
            v1=next(iter(counts)),
            plurality=best(counts.__getitem__),
            league=best(lambda c: rows[c]["league"]),
            delivered=best(lambda c: rows[c]["all_delivered"]),
            learned=best(learned.__getitem__),
        )

    def select(self, brief: MovingBrief, proposals, motions: Motions):
        proposals = tuple(proposals)
        return self.choose(proposals, measurements(brief, proposals, motions))["learned"]


def fit(x, y, penalty):
    """Ridge on uncentered differences. Drop features constant across every pair."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        y.ndim != 1
        or not y.size
        or x.shape != (y.size, len(COLUMNS))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Invalid difference fit")
    rms = np.sqrt(np.square(x).mean(axis=0))
    scale = np.divide(1, rms, out=np.zeros_like(rms), where=rms >= 1e-10)
    z = x * scale
    normal = (z.T @ z) / len(y) + np.eye(x.shape[1]) * penalty
    beta = np.linalg.solve(normal, (z.T @ y) / len(y))
    return Ranker(tuple((beta * scale).tolist()))


def train(x, y, mesh, strengths):
    """Choose regularization with no overlap of gear pairs inside each fold."""
    x, y, mesh = np.asarray(x, float), np.asarray(y, float), np.asarray(mesh)
    groups = np.unique(mesh)
    if mesh.shape != y.shape or len(groups) < 2 or len(strengths) < 1:
        raise ValueError("Need independent validation meshes")
    tuning = []
    for penalty in strengths:
        folds = {}
        prediction = np.zeros_like(y)
        for name in groups:
            test = mesh == name
            reg = fit(x[~test], y[~test], penalty)
            prediction[test] = x[test] @ reg.weights
            folds[str(name)] = dict(
                n=int(test.sum()), mse=float(np.square(y[test] - prediction[test]).mean())
            )
        tuning.append(
            dict(penalty=penalty, mse=float(np.square(y - prediction).mean()), folds=folds)
        )
    best = min(tuning, key=lambda r: (r["mse"], -r["penalty"]))
    return fit(x, y, best["penalty"]), dict(
        grid=tuning, penalty=best["penalty"], zero_mse=float(np.square(y).mean())
    )
