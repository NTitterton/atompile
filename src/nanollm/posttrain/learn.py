"""Supervision and policy-gradient self-play for a shared language output projection."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from .adapter import SparseLoRA, cross_entropy, targets
from .arena import game_for
from .encode import ACTION_ID
from .score import family


class Batch:
    def __init__(self, replay, head, device):
        self.rows = replay.rows
        self.hidden = replay.hidden.to(device)
        self.other = replay.other.to(device)
        self.device = device
        self.allowed, self.target = targets(self.rows, device)
        projection = head.base.to(device, dtype=torch.float32)
        self.native = torch.cat(
            [
                (part.float() @ projection.T).to(head.base.dtype).float()
                for part in self.hidden.split(2048)
            ]
        )

    def __len__(self):
        return len(self.rows)

    def feature_scale(self):
        rms = self.hidden.float().square().mean().sqrt().item()
        if not (0 < rms < 1e4):
            raise ValueError("Invalid features")
        return 1.0 / rms

    def init_model(self, settings, head):
        return SparseLoRA(
            self.hidden.shape[-1], settings["rank"], head.softcap, scale=self.feature_scale()
        ).to(self.device)

    def loss(self, model, ids, full_weight):
        logits = model(self.hidden[ids], self.native[ids])
        return cross_entropy(
            logits, self.other[ids], self.allowed[ids], self.target[ids], full_weight
        )

    @torch.no_grad()
    def project(self, model):
        return torch.cat(
            [
                model(h, native)
                for h, native in zip(self.hidden.split(1024), self.native.split(1024), strict=True)
            ]
        )

    def weight(self, weights):
        # Every example is used exactly once per epoch. Adjust loss weights to
        # avoid equating dataset size with the importance of a task.
        labels = [family(r.task) for r in self.rows]
        n = Counter(labels)
        if (
            set(n) != set(weights)
            or min(weights.values()) <= 0
            or not np.isclose(sum(weights.values()), 1)
        ):
            raise ValueError("Bad training mixture")
        return torch.tensor(
            [len(self) * weights[k] / n[k] for k in labels], dtype=torch.float32, device=self.device
        )


def update(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return norm.detach()


def supervised(model, train, config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["decay"])
    weight = train.weight(config["weight"])
    for epoch in range(1, config["epochs"] + 1):
        losses = []
        grads = []
        for ids in torch.randperm(len(train), device=train.device).split(config["batch"]):
            objective = train.loss(model, ids, config["full_weight"]) * weight[ids]
            grads.append(update(model, optimizer, objective.mean()))
            losses.append(objective.detach())
        yield dict(
            epoch=epoch,
            loss=torch.cat(losses).mean().item(),
            grad_norm=torch.stack(grads).mean().item(),
        )


class Referee:
    """Score the sampled codes, with no gradient from the simulator to either player."""

    def __init__(self, play, outcomes=None):
        payoffs = torch.full(play.allowed.shape, torch.nan)
        for i, ex in enumerate(play.rows):
            game = game_for(ex) if outcomes is None else outcomes[i]
            if ex.actions != game.actions or ex.split != "train":
                raise ValueError("Invalid training game")
            payoffs[i, [ACTION_ID[k] for k in game.actions]] = torch.as_tensor(
                game.robust, dtype=payoffs.dtype
            )
        if not torch.equal(play.allowed.cpu(), torch.isfinite(payoffs)):
            raise ValueError("Not all legal moves are scored")
        self.payoffs = payoffs.to(play.device)

    @torch.no_grad()
    def match(self, ids, moves, rivals):
        table = self.payoffs[ids]
        x = table.gather(1, moves)
        y = table.gather(1, rivals)
        gap = x - y
        score = 0.5 * gap.sign() + 0.5 * torch.tanh(3 * gap)
        return score, -score, x, y


def probabilities(logits, allowed, temperature):
    if temperature <= 0:
        raise ValueError("Nonpositive sampling temperature")
    return (logits.float() / temperature).masked_fill(~allowed, -1e30).log_softmax(dim=-1)


def gradient_loss(logp, sampled, reward, anchor, beta, bonus):
    # Leave-one-match-out baseline. Opponent samples and rewards are detached.
    count = reward.shape[1]
    if count < 2 or reward.requires_grad or anchor.requires_grad:
        raise ValueError("Expected independent matches and a frozen reference policy")
    advantage = (reward - reward.mean(dim=1, keepdim=True)) * (count / (count - 1))
    sampled_logp = logp.gather(1, sampled)
    pg = -(advantage * sampled_logp).mean()
    prob = logp.exp()
    kl = (prob * (logp - anchor)).sum(-1).mean()
    entropy = -(prob * logp).sum(-1).mean()
    return pg + beta * kl - bonus * entropy, kl.detach(), entropy.detach()


def self_play(model, play, train, config, *, referee=None):
    """Repeated symmetric duels against the current policy and a league of snapshots."""
    settings = config["rl"]
    simulator = Referee(play) if referee is None else referee
    n = settings["group"]
    temperature = settings["temperature"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=0.01)

    @torch.no_grad()
    def snapshot():
        return probabilities(play.project(model), play.allowed, temperature)

    anchor = snapshot()
    league = [anchor]
    science = torch.tensor(
        [i for i, row in enumerate(train.rows) if family(row.task) == "science"],
        device=play.device,
        dtype=torch.long,
    )
    for epoch in range(1, settings["epochs"] + 1):
        history = []
        for ids in torch.randperm(len(play), device=play.device).split(settings["batch"]):
            logits = model(play.hidden[ids], play.native[ids])
            policy = probabilities(logits, play.allowed[ids], temperature)
            with torch.no_grad():
                moves = torch.multinomial(policy.exp(), n, replacement=True)
                # Half of the opponents are drawn from the current model. For
                # the rest, choose a historical checkpoint independently per game.
                indexes = torch.randint(len(league), (len(ids),), device=play.device)
                rival = torch.stack([old[ids] for old in league], 1)
                rival = rival[torch.arange(len(ids), device=play.device), indexes]
                online = torch.rand(len(ids), 1, device=play.device) < 0.5
                opposing = torch.where(online, policy, rival)
                others = torch.multinomial(opposing.exp(), n, replacement=True)
                rewards, _, left, right = simulator.match(ids, moves, others)
            loss, kl, entropy = gradient_loss(
                policy, moves, rewards, anchor[ids], settings["kl"], settings["entropy"]
            )
            if settings["rehearsal"]:
                sample = torch.randint(len(science), (len(ids) // 2 + 1,), device=play.device)
                rehearsal = train.loss(model, science[sample], config["sft"]["full_weight"])
                loss = loss + settings["rehearsal"] * rehearsal.mean()
            norm = update(model, optimizer, loss)
            history.append(
                torch.stack(
                    [
                        rewards.mean(),
                        left.mean(),
                        right.mean(),
                        (rewards > 0).float().mean(),
                        (rewards == 0).float().mean(),
                        kl,
                        entropy,
                        norm,
                    ]
                )
                * len(ids)
            )
        league.append(snapshot())
        names = [
            "reward",
            "player_utility",
            "rival_utility",
            "wins",
            "ties",
            "kl",
            "entropy",
            "grad_norm",
        ]
        averages = torch.stack(history).sum(0) / len(play)
        yield dict(
            epoch=epoch,
            duels=n * len(play),
            snapshots=len(league),
            **dict(zip(names, averages.tolist(), strict=True)),
        )
