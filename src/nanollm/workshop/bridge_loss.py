"""Backpropagate from all designs to a small table of shared GPT-OSS scores."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from atompile import bridge_game as a

from . import support_game as game


@dataclass(frozen=True)
class Bank:
    index: torch.Tensor
    design: torch.Tensor
    challenge: torch.Tensor
    margin: torch.Tensor


def tensors(bank):
    if (
        bank.terms.shape != (len(bank), a.WEIGHTS)
        or bank.prior.shape != bank.margin.shape
        or bank.margin.shape != (len(bank), 4)
    ):
        raise ValueError("Bad bridge bank")
    prior = torch.as_tensor(bank.prior)
    return Bank(
        torch.as_tensor(bank.terms),
        prior.amin(dim=1).double() / (a.UNIT * a.TEMP),
        (-prior.double() / (a.UNIT * a.TEMP)).float(),
        torch.as_tensor(bank.margin).double() / a.UNIT,
    )


def table(z, base, menu, groups):
    if (
        z.shape != (a.CONTEXTS, a.WIDTH)
        or base.shape != z.shape
        or z.dtype != torch.float32
        or base.dtype != z.dtype
        or base.requires_grad
    ):
        raise ValueError("Unexpected player scores")
    d = z[: a.ACTIVE].double() - base[: a.ACTIVE].double()
    change = torch.cat([d[:, 0:1] - d[:, 1:2], d[:, 2:]], dim=1)
    scores = 2.0 * torch.tanh(change / 2.0)
    diff = scores[menu.index].mean(dim=1).float()
    x = diff[:, 0]
    y = diff[:, 1:] + menu.challenge
    return torch.cat([x[groups], y[groups].reshape(len(groups), 16)], dim=1)


def step(bank, groups, raw, base, cfg, phase, *, anchors=None):
    """Treat model readouts as leaves. Replay them in smaller batches after this pass."""
    z = raw.detach().requires_grad_(True)
    if z.device.type != "cpu" or groups.shape != (len(bank.margin) // 4, 4):
        raise ValueError("Expected full CPU score table")
    idx = torch.as_tensor(groups)
    scores = table(z, base, bank, idx)
    data = game.Menu(bank.design[idx], bank.margin[idx])
    with torch.no_grad():
        neutral = torch.zeros_like(scores)
        ref = None if anchors is None else (table(anchors, base, bank, idx), neutral)
    results = game.objectives(scores, neutral, data, cfg, phase, anchors=ref)
    means = results.mean(0)
    grad = torch.autograd.grad(means[:2].sum(), z)[0]
    if (
        torch.count_nonzero(grad[a.ACTIVE :])
        or not torch.isfinite(grad).all()
        or not torch.isfinite(means).all()
    ):
        raise ValueError("Invalid derivatives or nonzero padding contribution")
    return means.detach(), grad
