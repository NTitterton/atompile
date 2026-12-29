"""Exact policy gradients for full gear assignments and an independent torque tester."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from atompile import pattern_strategy as a


def exclusions(blocked, device):
    """A dot product picks one log probability per tooth, without repeated-index writes."""
    ids = torch.as_tensor(a.digit_table(blocked), device=device, dtype=torch.long)
    return F.one_hot(ids, num_classes=4).double().flatten(1)


def windows(p):
    """Index order is [i, i+1, i+2, i+3], with the last digit varying fastest."""
    if p.ndim != 3 or p.shape[1:] != (16, 4):
        raise ValueError("Expected 16 independent tooth distributions")
    pair = (p.unsqueeze(-1) * torch.roll(p, -1, 1).unsqueeze(-2)).flatten(2)
    return (pair.unsqueeze(-1) * torch.roll(pair, -2, 1).unsqueeze(-2)).flatten(2)


def probabilities(lp, blocked):
    if (
        lp.dtype != torch.float64
        or blocked.ndim != 2
        or blocked.shape[1] != 64
        or blocked.dtype != lp.dtype
    ):
        raise ValueError("Expected double log probabilities and an exclusion matrix")
    matrix = windows(lp.exp())
    illegal = (lp.flatten(1) @ blocked.T).exp().sum(1)
    return matrix, illegal


def payoff(lp, raw, blocked):
    """Return all eight load costs, including the same imbalance charge for each."""
    if raw.shape != (len(lp), 8, 16, 256) or raw.dtype != torch.int64:
        raise ValueError("Expected the original squared error tables")
    local, illegal = probabilities(lp, blocked)
    cost = (local[:, None] * raw.double()).sum((2, 3)) / a.SCALE
    return cost + a.FINE * illegal[:, None], illegal


def objectives(z, raw, anchor, q, blocked, cfg):
    if z.shape != (len(z), 16, 4) or q.shape != (len(z), 8) or z.shape != anchor.shape:
        raise ValueError("Wrong action or anchor dimensions")
    lp = F.log_softmax(z.double(), dim=-1)
    lq = F.log_softmax(q.double(), dim=-1)
    costs, illegal = payoff(lp, raw, blocked)
    ref = F.log_softmax(anchor.detach().double(), dim=-1)
    kl = (lp.exp() * (lp - ref)).sum(-1).mean(-1)
    pressure = (lq.exp() * (lq + math.log(8))).sum(-1)
    expected = (costs * lq.detach().exp()).sum(-1)
    adversarial = (costs.detach() * lq.exp()).sum(-1)
    return dict(
        loss=expected + cfg["designer_kl"] * kl,
        tester_loss=-adversarial + cfg["tester_kl"] * pressure,
        reward=-expected.detach(),
        kl=kl.detach(),
        tester_kl=pressure.detach(),
        illegal=illegal.detach(),
    )


def imitate(z, actions):
    if z.shape != (len(z), 16, 4) or actions.shape != (len(z), 16):
        raise ValueError("Wrong action dimensions")
    return (
        F.cross_entropy(z.double().flatten(0, 1), actions.flatten(), reduction="none")
        .view(-1, 16)
        .mean(-1)
    )
