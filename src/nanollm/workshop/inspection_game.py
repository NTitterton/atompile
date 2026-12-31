"""Simultaneous designer and inspector updates with exact finite-game expectations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from atompile import inspection_fit as cpu

p = cpu.p
D, T = cpu.D, cpu.T


@dataclass(frozen=True)
class Bank:
    valid: torch.Tensor
    prior: torch.Tensor
    hazard: torch.Tensor
    wins: torch.Tensor
    targets: torch.Tensor
    lost: torch.Tensor

    def take(self, idx):
        return Bank(
            *(
                a[idx]
                for a in (self.valid, self.prior, self.hazard, self.wins, self.targets, self.lost)
            )
        )


def tensors(board, device):
    return Bank(
        *(
            torch.as_tensor(item, device=device)
            for item in (
                board.observed > 0,
                board.designer,
                board.tester,
                board.strict,
                board.targets,
                board.lost,
            )
        )
    )


def logits(z, base, bank):
    n = len(z)
    if (
        z.shape != (n, cpu.COLS)
        or z.shape != base.shape
        or z.dtype != torch.float32
        or base.dtype != torch.float32
        or base.requires_grad
        or bank.prior.shape != (n, D)
        or bank.hazard.shape != (n, D, T)
        or bank.valid.shape != (n, T)
        or bank.valid.dtype != torch.bool
    ):
        raise ValueError("Invalid scores or priors")
    d, q = (z - base).double().split([D, T], dim=1)
    correction = torch.tanh(d - d.mean(1, keepdim=True))
    mean = q.masked_fill(~bank.valid, 0.0).sum(1, keepdim=True) / bank.valid.sum(1, keepdim=True)
    vulnerability = torch.tanh(q - mean)
    design = correction + 2.0 * bank.prior.double() / p.r.SCALE
    inspect = vulnerability[:, None, :] + 2.0 * bank.hazard.double() / p.r.SCALE
    lp = F.log_softmax(design, dim=1)
    unavailable = ~bank.valid[:, None, :]
    lq = F.log_softmax(inspect.masked_fill(unavailable, -torch.inf), dim=2)
    return lp, lq.masked_fill(unavailable, 0.0)


def teach(log, good):
    count = good.sum(-1).clamp_min(1)
    return -(log * good).sum(-1) / count


def objectives(z, base, bank, cfg, phase, *, anchors=None):
    if phase not in p.PHASES or (anchors is None) != (phase == "supervised"):
        raise ValueError("Wrong stage or anchor")
    lp, lq = logits(z, base, bank)
    with torch.no_grad():
        ref_p, ref_q = logits(*anchors, bank) if anchors is not None else (lp.detach(), lq.detach())
        teacher_p, teacher_q = (ref_p, ref_q) if phase == "fixed" else (lp.detach(), lq.detach())
        # The inspector sees the proposed edit. Their policy is a different
        # distribution over starts on every row of this payoff matrix.
        broken = (teacher_q.exp() * bank.valid[:, None, :] * bank.lost).sum(2)
        meet = 0.5 * (teacher_p.exp() + 1.0 / D)
    own = lp.exp()
    challenge = lq.exp() * bank.valid[:, None, :]
    strict = (own * bank.wins).sum(1)
    caught = (own * broken).sum(1)
    utility = strict - 0.5 * caught
    mixture = (meet * (challenge * bank.lost).sum(2)).sum(1)
    drift = (own * (lp - ref_p)).sum(1)
    pressure = (meet * (challenge * (lq - ref_q)).sum(2)).sum(1)
    if anchors is None:
        loss = teach(lp, bank.targets)
        value = teach(lq, bank.lost).mean(1)
    else:
        loss = -utility + cfg["designer_kl"] * drift
        value = -mixture + cfg["tester_kl"] * pressure
    return torch.stack((loss, value, strict, caught, utility, mixture, drift, pressure), 1)
