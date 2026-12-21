"""Load-conditioned neural policy on an atom-pair representation. No simulation at inference."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .catalog import choices
from .features import bases
from .game import GOALS, Brief
from .geometry import Bearing
from .mechanics import EV_TO_PN_NM, Metrics, metrics

WIDTH = 48
N_INPUT = 24


def targets(result: Metrics):
    return [
        np.arcsinh(result.support_nn),
        np.log1p(result.peak_torque_pn_nm / 0.25),
        np.log1p(result.barrier_mev / 0.1),
    ]


def describe(b: Bearing, estimate: np.ndarray):
    """Rotation and force statistics on 24 sampled poses, plus symmetry and size."""
    r = metrics(estimate)
    twist = np.abs(estimate[:, :, 4]) * EV_TO_PN_NM
    a, c = b.shaft, b.sleeve
    return [
        *targets(r),
        np.arcsinh(r.weakest_binding_ev),
        np.arcsinh(r.centering_mev / 100),
        np.log1p(twist.mean() / 0.25),
        np.log1p(twist.std() / 0.25),
        *np.log1p(twist.max(axis=1) / 0.25),
        *np.log1p(np.ptp(estimate[:, :, 0], axis=1) * 10000),
        b.gap,
        a.radius,
        c.span,
        b.register,
        np.log(c.size / 100),
        float(a.kind == "A"),
        float(c.kind == "A"),
        gcd(a.n, c.n) / a.n,
        c.n / a.n,
    ]


def descriptors(items, x, coeff):
    predictions = x @ coeff
    values = np.array([describe(b, p) for b, p in zip(items, predictions, strict=True)], dtype="f4")
    if values.shape != (len(items), N_INPUT) or not np.isfinite(values).all():
        raise ValueError("Invalid policy input")
    return torch.from_numpy(values)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("coeff", torch.zeros(6, dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(N_INPUT))
        self.register_buffer("scale", torch.ones(N_INPUT))
        self.encoder = nn.Sequential(
            nn.Linear(N_INPUT, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU()
        )
        self.physics = nn.Linear(WIDTH, 3)
        self.actor = nn.Sequential(nn.Linear(WIDTH + 6, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def encode(self, x):
        latent = self.encoder((x - self.mean) / self.scale)
        return latent, x[..., :3] + self.physics(latent)

    def forward(self, x, load, weight):
        latent, prediction = self.encode(x)
        margin = prediction[..., 0] - torch.asinh(load)
        cost = prediction[..., 1] + weight * x[..., 19]
        features = torch.stack(
            (
                margin,
                torch.tanh(10 * margin),
                prediction[..., 1],
                x[..., 19],
                torch.log(load),
                weight,
            ),
            dim=-1,
        )
        correction = self.actor(torch.cat((latent, features), dim=-1)).squeeze(-1)
        # Never let torque savings offset a predicted failure in the six-pose screen.
        # The gate uses the fixed pair head. A small smooth term prices uncertainty at its edge.
        minimum = torch.asinh(load)
        passes = (x[..., 0] >= minimum) & (x[..., 3] > 0) & (x[..., 4] > 0)
        fallback = -1000.0 + x[..., 0] - minimum
        return torch.where(
            passes, -5 * cost - 0.2 * F.softplus(-30 * margin) + correction, fallback
        )

    def save(self, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        save_file(self.state_dict(), str(dest), metadata={"architecture": "atompile-bearing-v1"})

    @classmethod
    def load(cls, path: Path):
        model = cls()
        model.load_state_dict(load_file(str(path)))
        model.eval()
        return model


@dataclass(frozen=True)
class Proposal:
    design: Bearing
    estimated_support_nn: float
    estimated_peak_torque_pn_nm: float
    estimated_barrier_mev: float


@torch.no_grad()
def propose(policy: Policy, brief: Brief, count=1, *, fresh=False) -> list[Proposal]:
    moves = list(choices(brief.shaft, fresh=fresh))
    if count <= 0 or not moves:
        raise ValueError("Expected a positive count and a shaft with available sleeves")
    x = descriptors(moves, bases(moves), policy.coeff.numpy())
    load = torch.full((len(moves),), float(brief.load_nn))
    logits = policy(x, load, torch.full_like(load, GOALS[brief.goal]))
    _, y = policy.encode(x)
    out = []
    for i in torch.argsort(logits, descending=True, stable=True).tolist()[:count]:
        out.append(
            Proposal(
                moves[i],
                float(torch.sinh(y[i, 0])),
                float(torch.expm1(y[i, 1]).clamp_min(0) * 0.25),
                float(torch.expm1(y[i, 2]).clamp_min(0) * 0.1),
            )
        )
    return out
