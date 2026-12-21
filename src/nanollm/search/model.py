"""A small shared policy for revising the language model's initial proposal."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .features import WIDTH, geometry


class Editor(nn.Module):
    """Learn from prior attempts with a sum over pairwise relative placements."""

    def __init__(self, cfg):
        super().__init__()
        h, m = cfg["hidden"], cfg["message"]
        self.budget = cfg["budget"]
        self.temperature = cfg["sft"]["temperature"]
        self.body = nn.Sequential(nn.Linear(WIDTH, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.prior = nn.Linear(h, 1)
        self.message = nn.Sequential(nn.Linear(13, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU())
        self.correction = nn.Sequential(
            nn.Linear(h + m + 1, h // 2), nn.SiLU(), nn.Linear(h // 2, 1)
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def encode(self, x):
        z = self.body(x)
        return z, self.prior(z).squeeze(-1)

    def observe(self, x, action, observation):
        # All candidates can compare their physical coordinates with the
        # measured action. The feedback has no entry for untried placements.
        coordinate = x[:, :, :3]
        selected = coordinate[torch.arange(len(x)), action]
        delta = coordinate - selected[:, None]
        same_register = (delta[:, :, 2:3] == 0).to(delta.dtype)
        y = observation[:, None].expand(-1, x.shape[1], -1)
        return self.message(torch.cat([delta, delta.abs(), same_register, y], dim=-1))

    def distribution(self, encoded, legal, step=0, memory=None):
        z, values = encoded
        scores = values / self.temperature
        if memory is not None:
            t = torch.full_like(scores, step / self.budget)
            context = torch.cat([z, memory / math.sqrt(step), t.unsqueeze(-1)], dim=-1)
            scores = scores + self.correction(context).squeeze(-1)
        return scores.masked_fill(~legal, -1e9).log_softmax(-1)

    @torch.no_grad()
    def propose(self, state):
        """Run against only an immutable public state, including a language-model opening."""
        if state.done:
            raise RuntimeError("No budget left")
        x = torch.from_numpy(geometry(state.request)).unsqueeze(0)
        legal = torch.ones(x.shape[:2], dtype=torch.bool)
        memory = None
        for code, y in state.history:
            a = state.request.actions.index(code)
            legal[0, a] = False
            msg = self.observe(x, torch.tensor([a]), torch.tensor([y.vector()], dtype=x.dtype))
            memory = msg if memory is None else memory + msg
        policy = self.distribution(self.encode(x), legal, len(state.history), memory)
        return state.request.actions[policy[0].argmax().item()]


@dataclass
class Trace:
    moves: torch.Tensor
    observations: torch.Tensor
    logp: torch.Tensor
    entropy: torch.Tensor
    first: torch.Tensor
    free: torch.Tensor

    @property
    def best(self):
        return self.observations[:, :, -1].cummax(1).values

    @property
    def solved(self):
        return self.observations[:, :, 4].cummax(1).values


def rollout(model, x, legal, measure, *, greedy=False, opening=None, feedback=True):
    """Query a private observer *after* each irrevocable move.

    Negative opening indices let the editor choose. A nonnegative index forces
    a supplied design as the first call and never receives a policy gradient.
    """
    if legal.shape != x.shape[:2] or (legal.sum(1) < model.budget).any():
        raise ValueError("Insufficient distinct actions")
    rows = torch.arange(len(x))
    if opening is None:
        opening = torch.full((len(x),), -1, dtype=torch.long)
    if (
        opening.shape != (len(x),)
        or opening.dtype != torch.long
        or (opening < -1).any()
        or (opening >= x.shape[1]).any()
        or not legal[rows[opening >= 0], opening[opening >= 0]].all()
    ):
        raise ValueError("Invalid opening move")
    encoded = model.encode(x)
    memory = None
    active = legal
    picks, obs, logps, entropies, flags = [], [], [], [], []
    for step in range(model.budget):
        dist = model.distribution(encoded, active, step, memory)
        if step == 0:
            first = dist
        free = (opening < 0) if step == 0 else torch.ones(len(x), dtype=torch.bool)
        with torch.no_grad():
            code = dist.argmax(1) if greedy else torch.multinomial(dist.exp(), 1).squeeze(1)
            code = torch.where(free, code, opening)
            if not active[rows, code].all():
                raise ValueError("Illegal or repeated candidate")
            active = active.clone()
            active[rows, code] = False
            measured = measure(code, step).detach()
            if measured.shape != (len(x), 6) or not torch.isfinite(measured).all():
                raise ValueError("Invalid feedback")
        picks.append(code)
        obs.append(measured)
        flags.append(free)
        logps.append(dist[rows, code])
        entropies.append(-(dist.exp() * dist).sum(-1))
        if feedback and step + 1 < model.budget:
            message = model.observe(x, code, measured)
            memory = message if memory is None else memory + message

    def combine(values):
        return torch.stack(values, dim=1)

    return Trace(
        combine(picks), combine(obs), combine(logps), combine(entropies), first, combine(flags)
    )


def lookup(table):
    rows = torch.arange(len(table))

    def observe(ids, step):
        return table[rows, ids]

    return observe
