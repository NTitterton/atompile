"""Exact expectation over every legal exchange and eight simultaneous attacks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from atompile import exchange_strategy as a

t = a.t
WIDTH = a.WIDTH


@dataclass(frozen=True)
class Games:
    edge: torch.Tensor
    valid: torch.Tensor
    winners: torch.Tensor
    reward: torch.Tensor
    active: np.ndarray

    def __len__(self):
        return len(self.edge)

    def take(self, idx):
        return self.edge[idx], self.valid[idx], self.winners[idx], self.reward[idx]


def pack(rows, gains, device):
    if len(rows) != len(gains) or not rows or len(rows) > 996:
        raise ValueError("Missing game")
    n = len(rows)
    limit = max(len(r["pairs"]) for r in rows)
    if not 1 <= limit <= a.api.MAX_PAIRS:
        raise ValueError("Wrong action count")
    shape = (n, limit)
    edge = np.zeros(shape, dtype=np.int64)
    valid = np.zeros(shape, dtype=bool)
    good = np.zeros(shape, dtype=bool)
    reward = np.zeros((*shape, 8), dtype=np.float64)
    active = []
    for j, (row, raw) in enumerate(zip(rows, gains, strict=True)):
        a.api.check(row)
        m = len(row["pairs"])
        x = t.validate(raw, m)[:, :8]
        i, k = np.asarray(row["pairs"]).T
        edge[j, :m] = i * WIDTH + k
        valid[j, :m] = True
        best = x.min(axis=1)
        good[j, :m] = best == best.max()
        if best.min() != best.max():
            active.append(j)
        g = x.astype(np.float64)
        y = np.where(x == t.FAILED, -1.0, g / (2000.0 + np.abs(g)))
        reward[j, :m] = (y + y.min(axis=1, keepdims=True)) * 0.5
    return Games(
        *(torch.as_tensor(x, device=device) for x in (edge, valid, good, reward)),
        np.asarray(active, dtype=np.int64),
    )


def logp(z, edge, valid):
    if (
        edge.shape != valid.shape
        or edge.ndim != 2
        or edge.dtype != torch.int64
        or valid.dtype != torch.bool
        or z.shape != (len(edge), WIDTH)
    ):
        raise ValueError("Incompatible chain policy and legal actions")
    # Each legal pair has a unique matrix address. The padding gathers the
    # unused diagonal and is assigned exactly zero gradient before reduction.
    h = z.double()
    joint = (h[..., None] + h[:, None, :]).flatten(1).gather(1, edge)
    scores = joint.masked_fill(~valid, -torch.inf)
    lp = torch.log_softmax(scores, dim=-1).masked_fill(~valid, 0)
    return lp, lp.exp().masked_fill(~valid, 0)


def teacher(z, game):
    edge, valid, best, _ = game
    lp, _ = logp(z, edge, valid)
    return -(lp * best).sum(1) / best.sum(1)


def objectives(z, game, anchor, attack, cfg):
    """Hold the opponent fixed in each player's gradient, including the penalties."""
    edge, valid, _, pay = game
    if (
        z.shape != anchor.shape
        or attack.shape != (len(edge), 8)
        or pay.shape != (*edge.shape, 8)
        or pay.dtype != torch.float64
    ):
        raise ValueError("Wrong payoff or reference policy")
    lp, p = logp(z, edge, valid)
    ref, _ = logp(anchor.detach(), edge, valid)
    lq = torch.log_softmax(attack.double(), dim=1)
    q = lq.exp()
    divergence = (p * (lp - ref)).sum(1)
    pressure = (q * (lq + math.log(8))).sum(1)
    costs = (p[..., None] * pay).sum(1)
    design = (costs * q.detach()).sum(1)
    stress = (costs.detach() * q).sum(1)
    return dict(
        loss=-design + cfg["designer_kl"] * divergence,
        tester_loss=stress + cfg["tester_kl"] * pressure,
        reward=design.detach(),
        kl=divergence.detach(),
        tester_kl=pressure.detach(),
    )
