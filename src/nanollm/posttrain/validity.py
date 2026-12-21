"""Separate output-format experiment. Keep the original comparison training code frozen."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .learn import gradient_loss, probabilities, update
from .score import family


def invalid_nll(scores, other, allowed):
    """Negative log probability of the legal set under the full vocabulary.

    This is label-free. "other" is the log normalizer of the unadapted vocabulary
    outside the response alphabet. Some alphabet entries are illegal on each task.
    """
    logits = scores.float()
    live = logits.masked_fill(~allowed, -torch.inf).logsumexp(-1)
    out = logits.masked_fill(allowed, -torch.inf).logsumexp(-1)
    return F.softplus(torch.logaddexp(other.float(), out) - live)


def experiment(model, play, train, config, referee, weight):
    from .optimize import sampled_match

    cfg = config["rl"]
    group = cfg["group"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)

    @torch.no_grad()
    def snapshot():
        return probabilities(play.project(model), play.allowed, cfg["temperature"])

    league = [snapshot()]
    science = torch.tensor(
        [i for i, row in enumerate(train.rows) if family(row.task) == "science"],
        device=play.device,
    )
    for epoch in range(1, cfg["epochs"] + 1):
        summary = []
        for ids in torch.randperm(len(play), device=play.device).split(cfg["batch"]):
            logits = model(play.hidden[ids], play.native[ids])
            allowed = play.allowed[ids]
            policy = probabilities(logits, allowed, cfg["temperature"])
            moves, rewards, left, right = sampled_match(policy, ids, referee, league, group)
            loss, kl, entropy = gradient_loss(
                policy, moves, rewards, league[0][ids], cfg["kl"], cfg["entropy"]
            )
            penalty = invalid_nll(logits, play.other[ids], allowed).mean()
            if weight:
                loss = loss + weight * penalty
            sample = torch.randint(len(science), (len(ids) // 2 + 1,), device=play.device)
            rehearsal = train.loss(model, science[sample], config["sft"]["full_weight"])
            loss = loss + cfg["rehearsal"] * rehearsal.mean()
            update(model, optimizer, loss)
            summary.append(
                torch.stack([left.mean(), right.mean(), kl, entropy, penalty.detach()]) * len(ids)
            )
        league.append(snapshot())
        stats = torch.stack(summary).sum(0) / len(play)
        yield dict(
            epoch=epoch,
            duels=group * len(play),
            **dict(
                zip(
                    ["utility", "rival", "kl", "entropy", "format_nll"], stats.tolist(), strict=True
                )
            ),
        )
