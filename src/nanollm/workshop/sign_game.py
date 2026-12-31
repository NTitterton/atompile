"""Exact expectations over the eight signs for the two live GPT-OSS players."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from atompile import sign_review as cpu

p = cpu.p


@dataclass(frozen=True)
class Bank:
    m: torch.Tensor
    y: torch.Tensor

    def take(self, idx):
        return Bank(self.m[idx], self.y[idx])


def tensors(bank, device):
    return Bank(torch.as_tensor(bank.m, device=device), torch.as_tensor(bank.y, device=device))


def logits(z, base, bank):
    n = len(z)
    if (
        not n
        or z.shape != (n, cpu.COLS)
        or base.shape != z.shape
        or base.requires_grad
        or z.dtype != torch.float32
        or base.dtype != torch.float32
        or bank.m.shape != (n, p.COLS)
        or bank.y.shape != bank.m.shape
        or bank.m.dtype != torch.float64
        or bank.y.dtype != torch.float64
    ):
        raise ValueError("Wrong game shape")
    delta = (z.double() - base.double()).reshape(n, 2, p.COLS, 2)
    f, q = (delta[:, :, :, 1] - delta[:, :, :, 0]).unbind(1)
    return f + bank.m, F.log_softmax(q, dim=1)


def objectives(z, base, bank, cfg, phase, *, anchors=None):
    if phase not in p.STAGES or (anchors is None) != (phase == "supervised"):
        raise ValueError("Wrong stage or anchor")
    a, b = logits(z, base, bank)
    f, q = a.sigmoid(), b.exp()
    y = bank.y
    with torch.no_grad():
        u, v = (a.detach(), b.detach()) if anchors is None else logits(*anchors, bank)
        other_u, other_v = (u, v) if phase == "fixed" else (a.detach(), b.detach())
        weights = (other_v.exp() + 1 / p.COLS) * 0.5
        challenged = (other_u.sigmoid() - y).square()
    squared = (f - y).square()
    brier = squared.mean(1)
    defend = (squared * weights).sum(1)
    challenge = 0.5 * ((q + 1 / p.COLS) * challenged).sum(1)
    exploit = (q * challenged).sum(1)
    kl = (
        f * (F.logsigmoid(a) - F.logsigmoid(u)) + (1 - f) * (F.logsigmoid(-a) - F.logsigmoid(-u))
    ).mean(1)
    kq = (q * (b - v)).sum(1)
    if anchors is None:
        loss = F.binary_cross_entropy_with_logits(a, y, reduction="none").mean(1)
        target = F.softmax(4 * (bank.m.sigmoid() - y).square(), dim=1)
        value = -(target * b).sum(1)
    else:
        loss = defend + cfg["designer_kl"] * kl
        value = -challenge + cfg["tester_kl"] * kq
    return torch.stack((loss, value, brier, defend, challenge, exploit, kl, kq), 1)
