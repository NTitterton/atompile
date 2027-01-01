"""Differentiable full-action game for repair and adversarial diameter selection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from atompile import support_policy as cpu

p = cpu.p


@dataclass(frozen=True)
class Menu:
    prior: torch.Tensor
    margin: torch.Tensor

    def take(self, idx):
        return Menu(self.prior[idx], self.margin[idx])


def tensors(bank, device):
    return Menu(
        torch.as_tensor(bank.prior, device=device), torch.as_tensor(bank.margin, device=device)
    )


def logits(z, base, menu):
    n = len(z)
    if (
        not n
        or z.shape != (n, cpu.COLS)
        or base.shape != z.shape
        or z.dtype != torch.float32
        or base.dtype != torch.float32
        or base.requires_grad
        or menu.prior.shape != (n, 4)
        or menu.margin.shape != (n, 4, 4)
        or menu.prior.dtype != torch.float64
        or menu.margin.dtype != torch.float64
        or menu.prior.requires_grad
        or menu.margin.requires_grad
    ):
        raise ValueError("Inconsistent game inputs")
    delta = z.double() - base.double()
    a = menu.prior + delta[:, :4]
    b = delta[:, 4:].reshape(n, 4, 4)
    return F.log_softmax(a, dim=-1), F.log_softmax(b, dim=-1)


def objectives(z, base, menu, cfg, phase, *, anchors=None):
    """Return one row per menu in cpu.LOSS order. Only the first two columns train."""
    if phase not in p.STAGES or (anchors is None) != (phase == "supervised"):
        raise ValueError("Different stage or teacher")
    a, b = logits(z, base, menu)
    x, y = a.exp(), b.exp()
    m = menu.margin
    with torch.no_grad():
        worst = m.amin(dim=-1)
        best = worst.amax(dim=-1)
        top = F.softmax(worst / cfg["temperature_mdeg"], dim=-1)
        low = F.softmax(-m / cfg["temperature_mdeg"], dim=-1)
        midpoint = best[:, None, None]
        utility = (
            torch.tanh((m - midpoint) / cfg["reward_scale_mdeg"])
            + torch.tanh((worst[:, :, None] - midpoint) / cfg["reward_scale_mdeg"])
        ) * 0.5
        if anchors is None:
            d, c = a.detach(), b.detach()
        else:
            d, c = logits(*anchors, menu)
        opponent_d, opponent_c = (
            (d.exp(), c.exp()) if phase == "fixed" else (x.detach(), y.detach())
        )
        pressure = (opponent_d + 0.25) * 0.5
        returns = (opponent_c * utility).sum(-1)
    design_ce = -(top * a).sum(-1)
    challenge_ce = -(low * b).sum(-1).mean(-1)
    design_kl = (x * (a - d)).sum(-1)
    challenge_kl = (y * (b - c)).sum(-1).mean(-1)
    expected = (y * utility).sum(-1)
    if anchors is None:
        loss, value = design_ce, challenge_ce
    else:
        loss = (
            -(x * returns).sum(-1) + cfg["designer_kl"] * design_kl + cfg["rehearsal"] * design_ce
        )
        value = (
            (pressure * expected).sum(-1)
            + cfg["tester_kl"] * challenge_kl
            + cfg["rehearsal"] * challenge_ce
        )
    margin = (x * worst).sum(-1)
    return torch.stack(
        (
            loss,
            value,
            margin,
            best - margin,
            (x * expected).sum(-1),
            (x * utility.mean(-1)).sum(-1),
            design_kl,
            challenge_kl,
            design_ce,
            challenge_ce,
        ),
        dim=1,
    )
