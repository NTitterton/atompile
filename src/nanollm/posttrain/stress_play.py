"""A designer proposes a mounting. Its opponent picks a physical test of that move."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from nanollm.gears import coordinate_inputs as features
from nanollm.gears import turn_arrays as ta

from . import coordinate_policy as cp
from .learn import gradient_loss, update

ARMS = ("uniform", "global", "conditional", "oracle")
MODES = ("spatial", "geometry")


class Tester(nn.Module):
    """The learned testers do not share any weights with the designer."""

    def __init__(self, spec, arm, n, seed):
        super().__init__()
        if arm not in ARMS or n not in (4, 36):
            raise ValueError("Unknown tester or trial set")
        self.arm = arm
        self.size = n
        if arm == "conditional":
            width = len(features.REQUEST_FEATURES) + len(features.MOVE_FEATURES)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(
                    seed + spec["streams"]["initialization"] * 100003
                )
                self.network = nn.Sequential(
                    nn.Linear(width, spec["width"]),
                    nn.SiLU(),
                    nn.Linear(spec["width"], spec["inner"]),
                    nn.SiLU(),
                    nn.Linear(spec["inner"], n),
                )
                nn.init.zeros_(self.network[-1].weight)
                nn.init.zeros_(self.network[-1].bias)
        elif arm == "global":
            self.logits = nn.Parameter(torch.zeros(n))
        else:
            self.register_buffer("constant", torch.zeros(n))

    @property
    def learned(self):
        return self.arm in ("conditional", "global")

    def forward(self, x, idx, proposals):
        if self.arm == "oracle":
            raise ValueError("The oracle needs the recorded outcomes for each proposed move")
        if proposals.ndim != 2 or len(idx) != len(proposals) or proposals.dtype != torch.long:
            raise ValueError("Expected one set of proposals per request")
        if self.arm == "conditional":
            context = x.context[idx, None, :].expand(-1, proposals.shape[1], -1)
            moves = x.moves[idx[:, None], proposals]
            return self.network(torch.cat([context, moves], -1)).log_softmax(-1)
        vec = self.logits if self.learned else self.constant
        return vec.log_softmax(-1).expand(*proposals.shape, self.size)


@dataclass(frozen=True)
class Contest:
    actions: torch.Tensor
    reference: torch.Tensor
    condition: torch.Tensor
    ordinary: torch.Tensor
    challenged: torch.Tensor
    logq: torch.Tensor | None

    @property
    def reward(self):
        return 0.5 * (self.ordinary + self.challenged)

    @property
    def advantage(self):
        return self.ordinary - self.challenged

    def objective(self, penalty):
        if self.logq is None or not self.logq.requires_grad or self.advantage.requires_grad:
            raise ValueError("This test rule has no policy update")
        chosen = self.logq.gather(-1, self.condition[..., None]).squeeze(-1)
        divergence = (self.logq.exp() * (self.logq + math.log(self.logq.shape[-1]))).sum(-1).mean()
        return -(self.advantage * chosen).mean() + penalty * divergence, divergence.detach()


def streams(cfg, seed):
    return {
        k: cp.game.generator(seed, i)
        for k, i in cfg["tester"]["streams"].items()
        if k != "initialization"
    }


def sample(tester, x, idx, actions, credit, rng):
    """The two conditions are sampled independently for each proposed action."""
    n = tester.size
    if (
        credit.ndim != 3
        or credit.shape != (len(x), ta.N, n)
        or credit.requires_grad
        or actions.ndim != 2
        or idx.ndim != 1
        or idx.dtype != torch.long
        or not len(idx)
        or (idx < 0).any()
        or (idx >= len(x)).any()
        or len(actions) != len(idx)
        or actions.dtype != torch.long
        or (actions < 0).any()
        or (actions >= ta.N).any()
    ):
        raise ValueError("Expected legal moves and a complete, detached outcome table")
    reference = torch.randint(n, actions.shape, generator=rng["reference"])
    logq = None
    if tester.arm != "oracle":
        logq = tester(x, idx, actions)
        condition = torch.multinomial(
            logq.detach().reshape(-1, n).exp(), 1, replacement=True, generator=rng["challenge"]
        ).reshape_as(actions)
    else:
        condition = credit[idx[:, None], actions].argmin(-1)
    return Contest(
        actions,
        reference,
        condition,
        credit[idx[:, None], actions, reference],
        credit[idx[:, None], actions, condition],
        logq,
    )


def optimizer(module, settings):
    return torch.optim.AdamW(
        module.parameters(), lr=settings["lr"], weight_decay=settings["decay"], foreach=False
    )


def train(designer, x, outcomes, cfg, seed, tester):
    """Both players use their pre-update distributions for every proposal in a batch."""
    spec = cfg["designer"]
    stage = cfg["tester"]
    batch = spec["batch"]
    group = spec["proposals"]
    z = outcomes.delivery
    if (
        len(x) != len(z)
        or len(x) % batch
        or group < 2
        or tester.size != z.shape[-1]
        or spec["gradient_clip"] != 1
        or stage["gradient_clip"] != 1
    ):
        raise ValueError("Changed sample budget or stress panel")
    actor = optimizer(designer, spec)
    rival = optimizer(tester, stage) if tester.learned else None
    anchor = designer.forecast(x)
    credit = torch.tensor(z, dtype=torch.float64)
    rng = streams(cfg, seed)
    for epoch in range(1, spec["epochs"] + 1):
        counts = torch.zeros(tester.size, dtype=torch.long)
        readings = []
        for idx in torch.randperm(len(x), generator=rng["shuffle"]).split(batch):
            logp = designer(x, idx).log_softmax(-1)
            proposals = torch.multinomial(
                logp.detach().exp(), group, replacement=True, generator=rng["actor"]
            )
            contest = sample(tester, x, idx, proposals, credit, rng)
            loss, kl, entropy = gradient_loss(
                logp, proposals, contest.reward, anchor[idx], spec["kl"], spec["entropy"]
            )
            if rival is not None:
                attack, penalty = contest.objective(stage["kl"])
                opponent_norm = update(tester, rival, attack)
            else:
                penalty = opponent_norm = 0.0
            norm = update(designer, actor, loss)
            counts += torch.bincount(contest.condition.flatten(), minlength=tester.size)
            readings.append(
                [
                    loss.item(),
                    float(kl),
                    float(entropy),
                    float(norm),
                    float(penalty),
                    float(opponent_norm),
                    contest.ordinary.double().mean().item(),
                    contest.challenged.double().mean().item(),
                ]
            )
        if not np.isfinite(readings).all() or counts.sum().item() != len(x) * group:
            raise ValueError("Invalid sampled trial record")
        columns = (
            "loss",
            "kl",
            "entropy",
            "gradient",
            "tester_kl",
            "tester_gradient",
            "ordinary",
            "challenged",
        )
        yield dict(
            epoch=epoch,
            updates=len(readings),
            tester_updates=len(readings) * int(tester.learned),
            proposals=len(x) * group,
            conditions=counts.tolist(),
            **dict(zip(columns, np.mean(readings, 0).tolist(), strict=True)),
        )
