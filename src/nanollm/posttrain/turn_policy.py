"""Supervision and policy-gradient play on 75 movable rows of a frozen GPT-OSS projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from nanollm.gears import turn_arrays as ta

from .adapter import SparseLoRA
from .learn import gradient_loss, update


@dataclass(frozen=True)
class Inputs:
    """Only the original hidden states, native logits and partition for other tokens."""

    hidden: torch.Tensor
    native: torch.Tensor
    other_log_z: torch.Tensor
    max_other: torch.Tensor

    def __post_init__(self):
        n = len(self)
        for k, (_, shape) in ta.COLUMNS["states"].items():
            v = getattr(self, k)
            if (
                not n
                or v.dtype != torch.float32
                or v.shape != (n, *shape)
                or v.device.type != "cpu"
                or v.requires_grad
                or not torch.isfinite(v).all()
            ):
                raise ValueError("Expected complete fixed GPT-OSS inputs")
        if (self.max_other > self.other_log_z).any():
            raise ValueError("Invalid log partition")

    def __len__(self):
        return len(self.hidden)

    @classmethod
    def read(cls, table, ids):
        return cls(**{k: torch.tensor(v) for k, v in ta.unpack("states", table, ids).items()})

    def scale(self):
        return float(self.hidden.double().square().mean().rsqrt())

    def logits(self, model, idx=slice(None)):
        return model(self.hidden[idx], self.native[idx])

    def penalty(self, z, idx):
        return F.softplus(self.other_log_z[idx] - z.logsumexp(-1))


def initialize(cfg, seed, scale):
    if (
        cfg["precision"] != "float32"
        or cfg["logits"] != ta.N
        or cfg["width"] != ta.WIDTH
        or cfg["gradient_clip"] != 1
        or cfg["reward"] != ta.RULE
    ):
        raise ValueError("Unexpected dimensions, training precision or payoff")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return SparseLoRA(ta.WIDTH, cfg["rank"], 0.0, scale=scale, outputs=ta.N)


def generator(seed, i):
    return torch.Generator(device="cpu").manual_seed(seed + 100003 * i)


def optimizer(model, cfg, step):
    return torch.optim.AdamW(
        model.parameters(), lr=cfg[step]["lr"], weight_decay=cfg["weight_decay"], foreach=False
    )


def preferred(prob):
    """One decision for an individual policy or an average of conditional distributions."""
    x = np.asarray(prob, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != ta.N
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or not np.allclose(x.sum(1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Invalid distribution")
    return x.round(10).argmax(-1)


@torch.no_grad()
def forecast(model, x):
    z = x.logits(model) if model is not None else x.native
    return z.softmax(-1).numpy(), dict(
        legal_mass=float((-x.penalty(z, slice(None))).exp().double().mean()),
        legal_top=int((z.amax(-1) > x.max_other).sum()),
        max_probability=float(z.softmax(-1).amax(-1).double().mean()),
    )


class Outcomes:
    def __init__(self, delivery):
        x = np.asarray(delivery, dtype=np.float64)
        if (
            x.ndim != 3
            or x.shape[1] != ta.N
            or x.shape[2] not in (4, 36)
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x > 1.01000001).any()
        ):
            raise ValueError("Expected legal rewards for the complete menu")
        self.delivery = x
        self.utility = torch.tensor(ta.utility(x), dtype=torch.float32)

    def match(self, ids, left, right):
        if left.shape != right.shape or left.ndim != 2 or len(ids) != len(left):
            raise ValueError("Unpaired moves")
        rows = ids.numpy()[:, None]
        a = self.delivery[rows, left.numpy()]
        b = self.delivery[rows, right.numpy()]
        return torch.tensor(ta.duel(a, b), dtype=torch.float32)

    def score(self, prob):
        action = preferred(prob)
        index = np.arange(len(action))
        return dict(
            actions=len(np.unique(action)),
            train_utility=float(self.utility[index, action].double().mean()),
            train_delivery=float(self.delivery[index, action].mean()),
        )


def batches(x, game, cfg, stream):
    n = len(x)
    if n != len(game.utility) or n % cfg["batch"]:
        raise ValueError("Expected matched full batches of requests")
    return torch.randperm(n, generator=stream).split(cfg["batch"])


def summary(network, x, game, epoch, stats):
    prob, meta = forecast(network, x)
    if not np.isfinite(stats).all():
        raise ValueError("Nonfinite optimization measure")
    loss, grad, penalty, kl, entropy, reward = np.mean(stats, axis=0).tolist()
    return dict(
        epoch=epoch,
        updates=len(stats),
        loss=loss,
        grad_norm=grad,
        legal_penalty=penalty,
        kl=kl,
        entropy=entropy,
        reward=reward,
        **meta,
        **game.score(prob),
    )


def supervise(network, x, game, cfg, seed):
    stage = cfg["sft"]
    opt = optimizer(network, cfg, "sft")
    order = generator(seed, 1)
    target = (game.utility / stage["temperature"]).softmax(1)
    for epoch in range(1, stage["epochs"] + 1):
        stats = []
        for idx in batches(x, game, cfg, order):
            logits = x.logits(network, idx)
            logp = logits.log_softmax(-1)
            penalty = x.penalty(logits, idx).mean()
            loss = -(target[idx] * logp).sum(-1).mean() + stage["full_weight"] * penalty
            norm = update(network, opt, loss)
            with torch.no_grad():
                prob = logp.exp()
                entropy = -(prob * logp).sum(-1).mean()
                value = (prob * game.utility[idx]).sum(-1).mean()
                stats.append(
                    [loss.item(), norm.item(), penalty.item(), 0.0, entropy.item(), value.item()]
                )
        yield summary(network, x, game, epoch, stats)


@torch.no_grad()
def draw(game, idx, logp, history, cfg, duel, actor, rival):
    """Choose one opponent per prompt, then draw independent actions for both players."""
    group = cfg["group"]
    actions = torch.multinomial(logp.exp(), group, True, generator=actor)
    if not duel:
        return actions, game.utility[idx].gather(1, actions), None, 0
    slot = torch.randint(len(history), (len(idx),), generator=rival)
    old = torch.stack([snapshot[idx] for snapshot in history], dim=1)[torch.arange(len(idx)), slot]
    current = torch.rand((len(idx), 1), generator=rival) < cfg["current"]
    other = torch.where(current, logp, old)
    opponents = torch.multinomial(other.exp(), group, True, generator=rival)
    return actions, game.match(idx, actions, opponents), opponents, int(current.sum())


def play(network, x, game, cfg, seed, *, duel):
    stage = cfg["rl"]
    opt = optimizer(network, cfg, "rl")
    order, actor, rival = [generator(seed, i) for i in (2, 3, 4)]

    @torch.no_grad()
    def frozen():
        return (x.logits(network) / stage["temperature"]).log_softmax(-1)

    history = [frozen()]
    for epoch in range(1, stage["epochs"] + 1):
        stats = []
        online = 0
        for idx in batches(x, game, cfg, order):
            logits = x.logits(network, idx)
            logp = (logits / stage["temperature"]).log_softmax(-1)
            actions, reward, _, matched = draw(game, idx, logp, history, stage, duel, actor, rival)
            online += matched
            pg, kl, entropy = gradient_loss(
                logp, actions, reward, history[0][idx], stage["kl"], stage["entropy"]
            )
            penalty = x.penalty(logits, idx).mean()
            loss = pg + stage["full_weight"] * penalty
            norm = update(network, opt, loss)
            stats.append(
                [
                    loss.item(),
                    norm.item(),
                    penalty.item(),
                    kl.item(),
                    entropy.item(),
                    reward.mean().item(),
                ]
            )
        history.append(frozen())
        yield dict(
            **summary(network, x, game, epoch, stats),
            current_prompts=online,
            duels=len(x) * stage["group"] if duel else 0,
            samples=len(x) * stage["group"],
        )
