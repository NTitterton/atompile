"""Small geometry-conditioned repair and stress policies trained in live mechanics."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import features as ft
from . import game as g

SIZES = (44, 44, 11, 13, 16)


def tensor(xs):
    return torch.tensor(np.asarray(xs), dtype=torch.float64)


class Actor(nn.Module):
    """Pool the four measurements and match a query to the legal atomic edits."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(22, 24), nn.Tanh(), nn.Linear(24, 16), nn.Tanh())
        self.merge = nn.Sequential(nn.Linear(42 + 32, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh())
        self.queries = nn.Linear(48, 2 * 16)
        self.keys = nn.Sequential(nn.Linear(19, 24), nn.Tanh(), nn.Linear(24, 16))
        self.prior = nn.Parameter(torch.zeros((2, 44)))
        self.moves = nn.Linear(48, sum(SIZES[2:]))
        self.register_buffer("geometry", tensor([ft.geometry(i) for i in (0, 1)]), persistent=False)

    def forward(self, x, y):
        h = self.encoder(y)
        z = self.merge(torch.cat((x, h.mean(1), h.amax(1)), dim=1))
        q = self.queries(z).reshape((-1, 2, 16))
        edits = torch.einsum("bsk,sik->bsi", q, self.keys(self.geometry)) / 4 + self.prior
        return (*edits.unbind(1), *self.moves(z).split(SIZES[2:], -1))


def local(parts):
    """Unlearned edits. Mutate either rotor, prefer small changes to the mount."""

    def row(v):
        p = tensor(v)
        return (p / p.sum())[None, :].expand(len(parts), -1)

    return [
        *(0.79 * F.one_hot(t, num_classes=44).double() + 0.21 / 44 for t in parts.T),
        row([20, 10, 10, 8, 8, 5, 5, 2, 2, 1, 1]),
        row([20, 10, 10, 7, 7, 4, 4, 3, 3, 2, 2, 1, 1]),
        row([60, 8, *([1] * 13), 8]),
    ]


def distribution(actor, x, y, parts):
    reference = local(parts)
    if actor is None:
        return reference
    probs = []
    for i, (raw, prior) in enumerate(zip(actor(x, y), reference, strict=True)):
        fraction = (0.42, 0.42, 0.62, 0.62, 0.34)[i]
        # Keep the untrained proposal in the support even under a very sharp
        # supervised policy. The actual mixture enters the policy gradient.
        probs.append(fraction * F.softmax(raw / 1.6, -1) + (1 - fraction) * prior)
    return probs


class Tester(nn.Module):
    """Each offer is a new, jointly perturbed installation, never a trajectory grade."""

    def __init__(self):
        super().__init__()
        self.machine = nn.Linear(42, 24)
        self.error = nn.Linear(7, 24)
        self.grade = nn.Sequential(nn.Tanh(), nn.Linear(24, 1))
        self.slope = nn.Linear(7, 1, bias=False)

    def forward(self, x, y):
        z = self.machine(x)[:, None, :] + self.error(y)
        raw = (self.grade(z) + self.slope(y)).squeeze(-1)
        uniform = g.settings()["training"]["mixture"]
        return (1 - uniform) * F.softmax(raw, -1) + uniform / y.shape[1]


def advice(tester, builds, slates):
    if len(slates) != len(builds) or any(
        len(x) != g.settings()["training"]["offers"] for x in slates
    ):
        raise ValueError("Expected a full set of installation offers for each build")
    if tester is None:
        return torch.full((len(builds), len(slates[0])), 1.0 / len(slates[0]), dtype=torch.float64)
    x = tensor([ft.design(b.program) for b in builds])
    y = tensor([[ft.disturbance(t) for t in row] for row in slates])
    return tester(x, y)


def quantiles(p, u):
    # One stream of uniforms per round across arms, even as distributions change.
    if (
        p.ndim != 2
        or len(p) != len(u)
        or not torch.isfinite(p).all()
        or (p <= 0).any()
        or not torch.allclose(p.sum(1), torch.ones_like(p[:, 0]))
    ):
        raise ValueError("Invalid move distribution")
    v = np.asarray(u)
    if not np.all((v >= 0) & (v < 1)):
        raise ValueError("Out-of-range move sample")
    cdf = np.cumsum(p.detach().numpy(), axis=1)
    cdf[:, -1] = 1.0
    return torch.from_numpy((v[..., None] >= cdf[:, None, :]).sum(axis=-1))


def choose(tester, parents, offers, seed, step):
    p = advice(tester, parents, offers)
    uniforms = np.random.default_rng([seed, 1, step]).random((len(parents), 1))
    ids = quantiles(p, uniforms)
    items = [q[i] for q, i in zip(offers, ids.flatten().tolist(), strict=True)]
    return items, ids, p


def observe(parents, stresses, groups):
    x = tensor([ft.design(b.program) for b in parents])
    y = tensor([ft.readings(r, s.trials()) for r, s in zip(groups, stresses, strict=True)])
    base = torch.tensor([ft.encoding(b.program, b.program)[:2] for b in parents])
    return x, y, base


@dataclass
class Proposals:
    children: list
    ids: torch.Tensor
    probs: list
    anchor: list

    def logprobs(self):
        return sum(
            p.log().gather(1, i) for p, i in zip(self.probs, self.ids.unbind(2), strict=True)
        )

    def regularization(self):
        kl = sum(
            (p * (p.log() - q.log())).sum(1) for p, q in zip(self.probs, self.anchor, strict=True)
        )
        entropy = -sum((p * p.log()).sum(1) for p in self.probs)
        return kl.mean(), entropy.mean()


def propose(actor, anchor, parents, features, seed, step):
    cfg = g.settings()["training"]
    shape = (len(parents), cfg["children"])
    ps = distribution(actor, *features)
    with torch.no_grad():
        ref = distribution(anchor, *features)
    rng = np.random.default_rng([seed, 2, step])
    ids = torch.stack([quantiles(p, rng.random(shape)) for p in ps], dim=-1)
    jitter = rng.standard_normal((*shape, 2))
    children = [
        [ft.action(b, a, r) for a, r in zip(row, delta, strict=True)]
        for b, row, delta in zip(parents, ids.tolist(), jitter, strict=True)
    ]
    return Proposals(children, ids, ps, ref)


def advantages(r):
    if r.shape[-1] < 2:
        raise ValueError("At least two independent samples are required")
    # Subtract the mean of the *other* independent samples.
    return (r - r.mean(dim=-1, keepdim=True)) * r.shape[-1] / (r.shape[-1] - 1)


def descend(loss, module, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.item(), norm=norm.item())


def learn_actor(proposal, payoff, actor, optimizer):
    cfg = g.settings()["training"]
    kl, entropy = proposal.regularization()
    cost = -(advantages(payoff) * proposal.logprobs()).mean()
    loss = cost + cfg["anchor_kl"] * kl - cfg["entropy"] * entropy
    return dict(**descend(loss, actor, optimizer), entropy=entropy.item(), kl=kl.item())


def learn_tester(ids, probs, payoff, tester, optimizer):
    # Conditional on the current population, offer draws in other lineages
    # are independent of this draw and give an action-independent baseline.
    utility = -payoff.mean(1)
    entropy = -(probs * probs.log()).sum(1).mean()
    cost = -(advantages(utility) * probs.log().gather(1, ids).flatten()).mean()
    loss = cost - g.settings()["training"]["tester_entropy"] * entropy
    return dict(
        **descend(loss, tester, optimizer), entropy=entropy.item(), value=utility.mean().item()
    )


def initialize(seed):
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    return Actor().double(), Tester().double()


def supervise(actor, data, seed):
    cfg = g.settings()["warm_start"]
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg["learning_rate"], foreach=False)
    x, y, _, labels = (torch.from_numpy(t) for t in data)
    history = []
    for epoch in range(cfg["epochs"]):
        costs = []
        order = np.random.default_rng([seed, 3, epoch]).permutation(len(labels))
        for idx in np.split(order, len(order) // cfg["batch"]):
            logits = actor(x[idx], y[idx])
            loss = sum(F.cross_entropy(p, a) for p, a in zip(logits, labels[idx].T, strict=True))
            costs.append(descend(loss, actor, opt)["loss"])
        history.append(math.fsum(costs) / len(costs))
    return history


def learner(actor, tester, arm):
    cfg = g.settings()["training"]
    if arm not in cfg["arms"]:
        raise ValueError("Unknown arm")

    def train(model, rate):
        return torch.optim.AdamW(
            model.parameters(), lr=cfg[rate], weight_decay=cfg["decay"], foreach=False
        )

    if arm == "local":
        return None, None, None, None, None
    anchor = copy.deepcopy(actor).requires_grad_(False)
    if arm == "frozen":
        return actor.requires_grad_(False), anchor, None, None, None
    if arm == "direct":
        return actor, anchor, None, train(actor, "actor_lr"), None
    return actor, anchor, tester, train(actor, "actor_lr"), train(tester, "tester_lr")
