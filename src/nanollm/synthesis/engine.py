"""Supervised optimization and live zero-sum matches for complete rotor assemblies."""

from __future__ import annotations

import math
import time

import torch

from nanollm.posttrain.optimize import optimizer_for, schedule

from .policy import draw, league_loss, likelihood


class Engine:
    def __init__(self, decoder, cfg, phase, train, play, arena, folder, identity):
        if phase not in ("sft", "rl") or train.role != "supervision" or play.role != "play":
            raise ValueError("Unexpected assembly training data")
        self.phase = phase
        self.decoder = decoder
        self.train = train
        self.play = play
        self.arena = arena
        self.folder = folder
        self.identity = identity
        self.seed = cfg["seed"] + (100000 if phase == "rl" else 0)
        self.cfg = dict(cfg[phase], temperature=1.0)
        self.pool = play if phase == "rl" else train
        self.optimizer = optimizer_for(decoder, dict(self.cfg, decay=self.cfg["weight_decay"]))
        self.steps = [
            [(i, batches) for batches in self.pool.epoch(self.seed + i, self.cfg["batch"])]
            for i in range(self.cfg["epochs"])
        ]
        self.total = sum(len(items) for items in self.steps)
        self.league = []

    @torch.no_grad()
    def opponents(self, policy, ids):
        # One independent historical policy choice per request. Within a request
        # all opponent moves are independent draws from this distribution.
        if not self.league:
            raise ValueError("No saved rival")
        prior = torch.stack([snap[ids] for snap in self.league], dim=1)
        selection = torch.randint(len(self.league), (len(ids),), device=ids.device)
        earlier = prior[torch.arange(len(ids), device=ids.device), selection]
        current = torch.rand(len(ids), 1, 1, device=ids.device) < 0.5
        return torch.where(current, policy, earlier)

    def compete(self, ids, policy, epoch, index, part):
        ctr = self.cfg["rivals"]
        active = draw(policy, ctr)
        opponents = draw(self.opponents(policy, ids), ctr)
        receipt = self.folder / "matches" / f"match-{index:05d}-{part:02d}.json"
        start = time.monotonic()
        reward, left, right = self.arena.contest(
            self.play, ids, active, opponents, epoch, receipt, self.identity
        )
        loss, kl, entropy = league_loss(policy, active, reward, self.league[0][ids], self.cfg)
        metrics = dict(
            utility=left,
            opponent=right,
            win=float((reward > 0).float().mean()),
            tie=float((reward == 0).float().mean()),
            payoff=float(reward.mean()),
            kl=float(kl.mean()),
            entropy=float(entropy.mean()),
            simulator_seconds_per_request=(time.monotonic() - start) / len(ids),
        )
        return loss, metrics

    def advance(self, step, index):
        torch.manual_seed(self.seed + index)
        rate = schedule(index, self.total, 0.05)
        for group, name in zip(self.optimizer.param_groups, ("lr", "head_lr"), strict=True):
            group["lr"] = self.cfg[name] * rate
        self.optimizer.zero_grad(set_to_none=True)
        epoch, batches = step
        total = sum(len(b) for b in batches)
        tokens = sum(b.source.tokens for b in batches)
        acc = {}
        for rank, chunk in enumerate(batches):
            ids = chunk.ids
            logits, background = self.decoder(chunk.source.read(self.pool.device))
            distribution, format_penalty = self.pool.policies(ids, logits, background)
            if self.phase == "sft":
                target = self.train.target[ids]
                loss = -likelihood(distribution, target[:, None, :])[:, 0] / 5
                fields = distribution.detach().argmax(-1) == target
                metrics = dict(
                    raw_ce=float(loss.detach().mean()),
                    field_accuracy=float(fields.float().mean()),
                    exact=float(fields.all(1).float().mean()),
                )
            else:
                loss, metrics = self.compete(ids, distribution, epoch, index, rank)
            full = loss + self.cfg["format"] * format_penalty
            (full.sum() / total).backward()
            metrics["loss"] = float(full.detach().mean())
            metrics["format_nll"] = float(format_penalty.detach().mean())
            for k, value in metrics.items():
                acc[k] = acc.get(k, 0.0) + value * len(ids) / total
        if not all(math.isfinite(v) for v in acc.values()):
            raise ValueError("Nonfinite assembly loss")
        norm = torch.nn.utils.clip_grad_norm_(self.decoder.trained(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        return dict(
            **acc,
            rows=total,
            tokens=tokens,
            duels=self.cfg["rivals"] * total if self.phase == "rl" else 0,
            grad_norm=float(norm),
            attention_lr=self.optimizer.param_groups[0]["lr"],
        )
