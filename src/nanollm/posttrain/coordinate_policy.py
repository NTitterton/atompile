"""Fit a shared action scorer with or without the frozen GPT-OSS prompt state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from nanollm.gears import coordinate_inputs as coords
from nanollm.gears import turn_arrays as ta

from . import turn_policy as game
from .learn import gradient_loss, update


@dataclass(frozen=True)
class Batch:
    context: torch.Tensor
    moves: torch.Tensor
    hidden: torch.Tensor | None

    def __post_init__(self):
        n = len(self)
        sizes = [
            (self.context, (n, len(coords.REQUEST_FEATURES))),
            (self.moves, (n, ta.N, len(coords.MOVE_FEATURES))),
        ]
        if self.hidden is not None:
            sizes.append((self.hidden, (n, ta.WIDTH)))
        if not n or any(
            v.shape != s
            or v.dtype != torch.float32
            or v.requires_grad
            or v.device.type != "cpu"
            or not torch.isfinite(v).all()
            for v, s in sizes
        ):
            raise ValueError("Expected ungraded placement inputs")

    def __len__(self):
        return self.context.shape[0]

    @classmethod
    def read(cls, rows, hidden, mode):
        context, moves = coords.batch([r["prompt"] for r in rows], mode["physical"])
        if mode["states"] != (hidden is not None):
            raise ValueError("Unexpected use of GPT-OSS prompt features")
        return cls(torch.from_numpy(context), torch.from_numpy(moves), hidden)


class Network(nn.Module):
    def __init__(self, cfg, name, seed):
        super().__init__()
        mode = cfg["variants"][name]
        spec = cfg["model"]
        width, inner = spec["width"], spec["inner"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            # Create all common layers first for exact paired initialization.
            self.common = nn.Linear(len(coords.REQUEST_FEATURES), width)
            self.candidate = nn.Linear(len(coords.MOVE_FEATURES), width, bias=False)
            self.score = nn.Sequential(
                nn.SiLU(), nn.Linear(width, inner), nn.SiLU(), nn.Linear(inner, 1, bias=False)
            )
            nn.init.zeros_(self.score[-1].weight)
            self.state = nn.Linear(ta.WIDTH, width, bias=False) if mode["states"] else None
        self.floor = spec["rms_floor"]
        if self.state is not None:
            self.register_buffer("center", torch.zeros(ta.WIDTH))
            self.register_buffer("scale", torch.zeros(1))

    @torch.no_grad()
    def fit_scale(self, x):
        if self.state is None:
            if x.hidden is not None:
                raise ValueError("The geometry control must not receive hidden states")
            return
        if x.hidden is None or self.scale.item() != 0:
            raise ValueError("Fit exactly once on the supervised inputs")
        self.center.copy_(x.hidden.double().mean(0).float())
        rms = (x.hidden.double() - self.center.double()).square().mean().sqrt()
        self.scale.fill_(1 / max(rms.item(), self.floor))

    def forward(self, x, idx):
        h = self.common(x.context[idx])
        if self.state is not None:
            if x.hidden is None or self.scale.item() <= 0:
                raise ValueError("Missing state or fitted normalization")
            h = h + self.state((x.hidden[idx] - self.center) * self.scale)
        elif x.hidden is not None:
            raise ValueError("Unexpected state on a geometry-only run")
        z = h[:, None, :] + self.candidate(x.moves[idx])
        return self.score(z).squeeze(-1)

    @torch.no_grad()
    def forecast(self, x, batch=96):
        return torch.cat(
            [self(x, idx).log_softmax(-1) for idx in torch.arange(len(x)).split(batch)]
        )


def train(network, x, outcomes, cfg, seed, step):
    """One pass through the fitting role per epoch and fresh optimizer for each stage."""
    sft = step == "sft"
    if step not in cfg["steps"] or len(x) != len(outcomes.utility):
        raise ValueError("Unmatched game or training mode")
    opt = cfg["optimization"]
    if opt["gradient_clip"] != 1 or len(x) % opt["batch"]:
        raise ValueError("Unmatched training budget")
    lr = opt["sft_lr" if sft else "rl_lr"]
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=lr, weight_decay=opt["decay"], foreach=False
    )
    if sft:
        network.fit_scale(x)
        target = (outcomes.utility / opt["temperature"]).softmax(-1)
    history = [] if sft else [network.forecast(x)]
    order = game.generator(seed, 1 if sft else 2)
    actor, rival = (game.generator(seed, i) for i in (3, 4))
    for epoch in range(1, opt["epochs"] + 1):
        measurements = []
        matches = 0
        for ids in torch.randperm(len(x), generator=order).split(opt["batch"]):
            p = network(x, ids).log_softmax(-1)
            if sft:
                loss = -(p * target[ids]).sum(-1).mean()
                kl = 0.0
                entropy = float(-(p.detach().exp() * p.detach()).sum(-1).mean())
            else:
                actions, reward, _, count = game.draw(
                    outcomes, ids, p, history, opt, step == "league", actor, rival
                )
                matches += count
                loss, kl, entropy = gradient_loss(
                    p, actions, reward, history[0][ids], opt["kl"], opt["entropy"]
                )
            norm = update(network, optimizer, loss)
            measurements.append([loss.item(), float(norm), float(kl), float(entropy)])
        final = network.forecast(x)
        if not sft:
            history.append(final)
        if not np.isfinite(measurements).all() or not torch.isfinite(final).all():
            raise ValueError("Non-finite coordinate fit")
        mean, gradient, diversity, entropy = np.mean(measurements, 0).tolist()
        yield dict(
            epoch=epoch,
            updates=len(measurements),
            loss=mean,
            gradient=gradient,
            kl=diversity,
            entropy=entropy,
            current_prompts=matches,
            samples=0 if sft else len(x) * opt["group"],
            duels=len(x) * opt["group"] if step == "league" else 0,
            **outcomes.score(final.exp().numpy()),
        )
