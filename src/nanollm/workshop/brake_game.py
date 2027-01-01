"""Two GPT-OSS policies on the complete sixteen-by-sixteen measured game."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from atompile import brake_review as cpu

p = cpu.p


def tensors(bank, device):
    return torch.as_tensor(cpu.utility(bank), device=device)


def logits(z, base):
    if (
        z.ndim != 2
        or not len(z)
        or z.shape != (len(z), cpu.COLS)
        or base.shape != z.shape
        or z.dtype != torch.float32
        or base.dtype != torch.float32
        or base.requires_grad
    ):
        raise ValueError("Unmatched raw GPT-OSS scores")
    gaps = (z.double() - base.double()).reshape(len(z), 2, p.COLS, 2)
    return F.log_softmax(gaps[:, :, :, 1] - gaps[:, :, :, 0], dim=2).unbind(1)


def objectives(z, base, values, cfg, phase, *, anchors=None):
    if (
        phase not in p.STAGES
        or (anchors is None) != (phase == "supervised")
        or values.shape != (len(z), p.COLS, p.COLS)
        or values.dtype != torch.float64
        or values.requires_grad
    ):
        raise ValueError("Wrong phase, opponents or measurements")
    a, b = logits(z, base)
    x, y = a.exp(), b.exp()
    avg = values.mean(2)
    regret = values.amax(dim=1, keepdim=True) - values
    with torch.no_grad():
        u, v = (a.detach(), b.detach()) if anchors is None else logits(*anchors)
        if u.shape != a.shape or v.shape != b.shape:
            raise ValueError("Anchor cases differ")
        other_d, other_i = (u.exp(), v.exp()) if phase == "fixed" else (x.detach(), y.detach())
        # The designer is exposed to a mostly uniform set of openings.
        q = (1 - cfg["designer_live"]) / p.COLS + cfg["designer_live"] * other_i
        # The inspector receives credit for regret a better feasible edit could avoid.
        r = (1 - cfg["inspector_live"]) / p.COLS + cfg["inspector_live"] * other_d
        payoff = (values * q[:, None, :]).sum(2)
        losses = (regret * r[:, :, None]).sum(1)
    overall = (x * avg).sum(1)
    targeted = (x * payoff).sum(1)
    earned = (y * losses).sum(1)
    peak = losses.amax(1)
    kl = (x * (a - u)).sum(1)
    kq = (y * (b - v)).sum(1)
    if phase == "supervised":
        good = F.softmax(avg / cfg["designer_temperature"], dim=1)
        bad = F.softmax(regret.mean(1) / cfg["inspector_temperature"], dim=1)
        loss = -(good * a).sum(1)
        inspect = -(bad * b).sum(1)
    else:
        loss = cfg["multiplier"] * (cfg["designer_kl"] * kl - targeted)
        inspect = cfg["multiplier"] * (cfg["tester_kl"] * kq - earned)
    return torch.stack((loss, inspect, overall, targeted, earned, peak, kl, kq), dim=1)
