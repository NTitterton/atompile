"""Supervision and self-play with gradients through the top transformer blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .adapter import cross_entropy
from .learn import Referee, gradient_loss, probabilities
from .moving_arena import game_for
from .validity import invalid_nll


def schedule(step, total, warmup):
    if not 0 <= step < total or not 0 <= warmup < 1:
        raise ValueError("Invalid schedule or step")
    ramp = math.ceil(warmup * total)
    if step < ramp:
        return (step + 1) / ramp
    progress = (step - ramp) / max(1, total - 1 - ramp)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def optimizer_for(decoder, settings):
    head = list(decoder.action.parameters())
    body = [p for p in decoder.trained() if all(p is not q for q in head)]
    if not body or len(body) != len(decoder.adapters) * 2:
        raise ValueError("Decoder must have two active factors per attention projection")
    return torch.optim.AdamW(
        [dict(params=body, lr=settings["lr"]), dict(params=head, lr=settings["head_lr"])],
        weight_decay=settings["decay"],
    )


@dataclass
class Step:
    group: list
    rehearsal: list

    @property
    def count(self):
        return sum(len(p) for p in self.group)

    @property
    def reviewed(self):
        return sum(len(p) for p in self.rehearsal)

    @property
    def tokens(self):
        return sum(p.source.tokens for p in self.group + self.rehearsal)


def steps_for(settings, phase, train, play):
    if phase not in ("sft", "rl"):
        raise ValueError(phase)
    cfg = settings[phase]
    rl = phase == "rl"
    data = play if rl else train
    schedule = []
    for index in range(cfg["epochs"]):
        seed = settings["seed"] + 1000 * rl + index
        batches = data.epoch(seed, cfg["batch"])
        if rl:
            reviews = train.rehearse(seed + 500, batches, cfg["rehearsal_fraction"])
        else:
            reviews = [[] for _ in batches]
        schedule.append([Step(g, s) for g, s in zip(batches, reviews, strict=True)])
    return schedule


def supervised_microbatch(decoder, train, chunk, full_weight):
    ids = chunk.ids
    scores, other = decoder(chunk.source.read(train.device))
    return cross_entropy(scores, other, train.allowed[ids], train.target[ids], full_weight)


def sampled_match(policy, ids, referee, league, group):
    """Make an independent coin flip between a current or historical rival per brief."""
    if not league or group < 2:
        raise ValueError("No opponent or insufficient games")
    device = policy.device
    with torch.no_grad():
        moves = torch.multinomial(policy.exp(), group, replacement=True)
        which = torch.randint(len(league), (len(ids),), device=device)
        history = torch.stack([previous[ids] for previous in league], 1)
        past = history[torch.arange(len(ids), device=device), which]
        current = torch.rand(len(ids), 1, device=device) < 0.5
        opponent = torch.where(current, policy, past)
        rivals = torch.multinomial(opponent.exp(), group, replacement=True)
        reward, _, left, right = referee.match(ids, moves, rivals)
        return moves, reward, left, right


class Engine:
    def __init__(self, decoder, settings, phase, train, play, *, referee=None):
        self.decoder, self.train, self.play = decoder, train, play
        self.settings = settings
        self.phase = phase
        self.cfg = settings[phase]
        self.full = settings["sft"]["full_weight"]
        self.optimizer = optimizer_for(decoder, self.cfg)
        self.steps = steps_for(settings, phase, train, play)
        self.total = sum(map(len, self.steps))
        self.league = []
        if phase == "rl":
            self.referee = referee or Referee(play, outcomes=[game_for(e) for e in play.rows])
            if len(self.referee.payoffs) != len(play):
                raise ValueError("Self-play population does not match observations")
        else:
            self.weight = train.weights(self.cfg["weight"])

    def supervise(self, step):
        losses = []
        for part in step.group:
            loss = supervised_microbatch(self.decoder, self.train, part, self.full)
            objective = (self.weight[part.ids] * loss).sum() / step.count
            objective.backward()
            losses.append(objective.detach())
        return {"loss": torch.stack(losses).sum().item()}

    def contest(self, step):
        cfg = self.cfg
        history = []
        for chunk in step.group:
            ids = chunk.ids
            # No teacher label or stress target participates in a policy forward.
            scores, other = self.decoder(chunk.source.read(self.play.device))
            policy = probabilities(scores, self.play.allowed[ids], cfg["temperature"])
            moves, reward, left, right = sampled_match(
                policy, ids, self.referee, self.league, cfg["group"]
            )
            loss, kl, entropy = gradient_loss(
                policy, moves, reward, self.league[0][ids], cfg["kl"], cfg["entropy"]
            )
            format_nll = invalid_nll(scores, other, self.play.allowed[ids]).mean()
            if cfg.get("format_weight", 0):
                loss = loss + cfg["format_weight"] * format_nll
            (loss * (len(chunk) / step.count)).backward()
            history.append(
                torch.stack(
                    [
                        loss.detach(),
                        reward.mean(),
                        left.mean(),
                        right.mean(),
                        (reward > 0).float().mean(),
                        (reward == 0).float().mean(),
                        kl,
                        entropy,
                        format_nll.detach(),
                    ]
                )
                * len(chunk)
            )
        names = [
            "loss",
            "reward",
            "utility",
            "opponent",
            "wins",
            "ties",
            "kl",
            "entropy",
            "format_nll",
        ]
        avg = torch.stack(history).sum(0) / step.count
        result = dict(zip(names, avg.tolist(), strict=True))
        review = 0.0
        for chunk in step.rehearsal:
            losses = supervised_microbatch(self.decoder, self.train, chunk, self.full)
            loss = losses.sum() / step.reviewed
            (loss * cfg["rehearsal"]).backward()
            review += loss.detach().item()
        return dict(**result, rehearsal_loss=review, duels=step.count * cfg["group"])

    def advance(self, step, index):
        # A restart at this index draws the same games, including on a fresh process.
        torch.manual_seed(self.settings["seed"] + index)
        factor = schedule(index, self.total, self.cfg["warmup"])
        for group, label in zip(self.optimizer.param_groups, ("lr", "head_lr"), strict=True):
            group["lr"] = self.cfg[label] * factor
        self.optimizer.zero_grad(set_to_none=True)
        metrics = self.supervise(step) if self.phase == "sft" else self.contest(step)
        norm = torch.nn.utils.clip_grad_norm_(
            self.decoder.trained(), 1.0, error_if_nonfinite=True
        ).item()
        self.optimizer.step()
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Training produced a nonfinite metric")
        return dict(
            **metrics,
            grad_norm=norm,
            attention_lr=self.optimizer.param_groups[0]["lr"],
            rows=step.count,
            tokens=step.tokens,
            reviewed=step.reviewed,
        )


def epoch_summary(history):
    if not history:
        raise ValueError("No updates to summarize")
    counts = {"rows", "tokens", "reviewed", "duels", "seconds"}
    last = {"attention_lr"}
    n = sum(s["rows"] for s in history)
    out = {}
    for key in history[0]:
        if key in last:
            out[key] = history[-1][key]
        elif key in counts:
            out[key] = sum(s[key] for s in history)
        elif key == "rehearsal_loss":
            out[key] = sum(s[key] * s["reviewed"] for s in history) / max(
                1, sum(s["reviewed"] for s in history)
            )
        else:
            out[key] = sum(s[key] * s["rows"] for s in history) / n
    return dict(updates=len(history), **out)
