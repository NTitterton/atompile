"""First-order alignment, single-token prediction quality and a radial regression control."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from nanollm import local_axes as axes
from nanollm.posttrain.encode import ACTION_ID
from nanollm.posttrain.learn import Referee

IDS = [ACTION_ID[a] for a in axes.ACTIONS]


@dataclass
class Contest:
    actions: tuple
    robust: np.ndarray


def payoff(ex):
    if ex.actions != axes.ACTIONS:
        raise ValueError("Wrong force menu")
    info = json.loads(ex.details)
    if ex.task == "force_local":
        values = np.asarray(info["alignment"])
    elif ex.task == "force":
        force = np.asarray(info["target_force_ev_a"])
        values = axes.SIGNED @ force / np.linalg.norm(force)
    else:
        raise ValueError("Wrong type of force example")
    if (
        values.shape != (6,)
        or axes.ACTIONS[values.argmax()] != ex.answer
        or not np.allclose(values[::2], -values[1::2])
        or not np.isclose(np.linalg.norm(values[::2]), 1)
    ):
        raise ValueError("Inconsistent force projection")
    return values


def referee(play):
    return Referee(play, [Contest(e.actions, payoff(e)) for e in play.rows])


def outcomes(align, labels):
    rows = np.arange(len(align))
    picked = align[rows, labels]
    return dict(
        rows=len(rows),
        alignment=float(picked.mean()),
        correct=int((labels == align.argmax(1)).sum()),
        accuracy=float((labels == align.argmax(1)).mean()),
        downhill=float((picked > 0).mean()),
        counts=dict(sorted(Counter(axes.ACTIONS[v] for v in labels).items())),
    )


def distribution(scores, other):
    """Return the six conditional probabilities and their share of full vocabulary mass."""
    if not torch.isfinite(scores).all() or not torch.isfinite(other).all():
        raise ValueError("Nonfinite logits")
    legal = scores[:, IDS].double()
    mass = legal.logsumexp(-1) - torch.logaddexp(scores.double().logsumexp(-1), other.double())
    return legal.softmax(-1).cpu().numpy(), mass.exp().cpu().numpy()


class Score:
    def __init__(self, rows):
        self.rows = rows
        self.values = np.stack([payoff(r) for r in rows])

    def summarize(self, scores, other, *, predictions):
        q, mass = distribution(scores, other)
        chosen = q.argmax(1)
        stats = outcomes(self.values, chosen)
        target = self.values.argmax(1)
        stats.update(
            conditional_nll=float(-np.log(q[np.arange(len(target)), target].clip(1e-300)).mean()),
            legal_mass=float(mass.mean()),
            expected_alignment=float(np.sum(q * self.values, axis=1).mean()),
        )
        result = dict(
            score=stats["alignment"],
            components={k: stats[k] for k in ("accuracy", "downhill", "legal_mass")},
            summary=stats,
        )
        if not predictions:
            return result
        details = [
            dict(id=r.id, choice=axes.ACTIONS[k], probability=p.tolist(), legal_mass=float(m))
            for r, k, p, m in zip(self.rows, chosen, q, mass, strict=True)
        ]
        return result, details


def neighbors(text):
    """Read only printed inputs. No labels, raw offsets, reference energies or source IDs."""
    lines = text.splitlines()
    if (
        not lines[0].startswith("Choose the force direction on ")
        or lines[2] != "Neighbor x y z distance, in 0.001 Å"
    ):
        raise ValueError("Expected local force prompt")
    center = lines[0].split()[5]
    for row in lines[3:-2]:
        symbol, x, y, z, distance = row.split()
        vec = np.array([int(x), int(y), int(z)], dtype=float)
        r = int(distance) / 1000
        if not 0.35 <= r <= 5 or abs(np.linalg.norm(vec) / 1000 - r) > 0.002:
            raise ValueError("Invalid displayed distance")
        yield (center, symbol), vec / np.linalg.norm(vec), r


@dataclass
class Radial:
    """Learn a piecewise linear function of distance for frequent ordered element pairs."""

    groups: dict
    weights: np.ndarray | None = None

    def features(self, prompts):
        data, rows, cols = [], [], []
        # Common radial curve plus at most 64 learned element-pair corrections.
        for i, text in enumerate(prompts):
            for pair, vec, r in neighbors(text):
                u = (r - 0.35) / 0.05
                low = min(int(u), 92)
                groups = (0, self.groups[pair]) if pair in self.groups else (0,)
                for k in groups:
                    for index, fraction in ((low, 1 - (u - low)), (low + 1, u - low)):
                        rows.extend((3 * i, 3 * i + 1, 3 * i + 2))
                        cols.extend([95 * k + index] * 3)
                        data.extend(vec * fraction)
        return csr_matrix(
            (data, (rows, cols)), shape=(3 * len(prompts), (len(self.groups) + 1) * 95)
        )

    @classmethod
    def fit(cls, train):
        counts = Counter(pair for ex in train for pair, _, _ in neighbors(ex.prompt))
        most = sorted(counts, key=lambda p: (-counts[p], p))[:64]
        model = cls({p: i + 1 for i, p in enumerate(most)})
        x = model.features([r.prompt for r in train])
        y = np.stack([payoff(r)[::2] for r in train]).ravel()
        model.weights = lsqr(x, y, damp=1, iter_lim=150, atol=1e-9, btol=1e-9)[0]
        return model

    def choose(self, prompts):
        v = (self.features(prompts) @ self.weights).reshape(-1, 3)
        return (v @ axes.SIGNED.T).argmax(1)


def intervals(groups, values, cfg):
    """Percentile intervals for paired row means, resampling reduced compositions as blocks."""
    keys, ids = np.unique(groups, return_inverse=True)
    if len(keys) < 2 or cfg["unit"] != "reduced composition":
        raise ValueError("No independent compositions")
    totals = np.stack([np.bincount(ids, v) for v in values.values()], axis=1)
    counts = np.bincount(ids)
    rng = np.random.default_rng(cfg["seed"])
    samples = []
    for start in range(0, cfg["samples"], 128):
        m = min(128, cfg["samples"] - start)
        take = rng.integers(len(keys), size=(m, len(keys)))
        samples.append(totals[take].sum(axis=1) / counts[take].sum(axis=1, keepdims=True))
    lower, upper = np.quantile(np.concatenate(samples), (0.025, 0.975), axis=0)
    return {
        k: dict(delta=float(np.mean(v)), percentile95=[float(lower[j]), float(upper[j])])
        for j, (k, v) in enumerate(values.items())
    }
