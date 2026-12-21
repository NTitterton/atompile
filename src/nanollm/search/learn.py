"""Supervised nominal calibration followed by policy gradients from five-move duels."""

from __future__ import annotations

import copy
import time

import torch
from torch.nn import functional as F

from .model import lookup, rollout


def copy_policy(model):
    return copy.deepcopy(model).eval().requires_grad_(False)


def nominal_loss(model, x, legal, observations, cfg):
    """Fit only the nominal response, including examples with tied outcomes."""
    encoded = model.encode(x)
    value = encoded[1]
    logp = model.distribution(encoded, legal)
    nominal = observations[:, :, 0]
    target = (nominal / cfg["temperature"]).masked_fill(~legal, -1e9).softmax(-1)
    distance = F.smooth_l1_loss(value, nominal, reduction="none", beta=0.2)
    error = distance.masked_fill(~legal, 0).sum(-1) / legal.sum(-1)
    return -(target * logp).sum(-1) + cfg["regression"] * error


def returns(left, right):
    """Compute future returns for a zero-sum game scored after every call."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("A duel requires two trajectories at the same budget")
    gap = left - right
    reward = 0.5 * gap.sign() + 0.5 * torch.tanh(3 * gap)
    value = reward.flip(-1).cumsum(-1).flip(-1) / left.shape[1]
    return value, -value


def leave_one_out(values, k):
    if k < 2 or len(values) % k or values.requires_grad:
        raise ValueError("Expected multiple independent samples per problem")
    grouped = values.view(-1, k, values.shape[1])
    baseline = (grouped.sum(1, keepdim=True) - grouped) / (k - 1)
    return (grouped - baseline).reshape_as(values)


def policy_loss(model, x, legal, data, cfg, league):
    k = cfg["trajectories"]
    x, legal, data = [v.repeat_interleave(k, dim=0) for v in (x, legal, data)]
    measure = lookup(data)
    with torch.no_grad():
        # Half the time both designers have to revise the same random first
        # attempt. The other episodes begin with independent policy choices.
        opening = torch.multinomial(legal.float(), 1).squeeze(1)
        opening[torch.rand(len(x)) >= cfg["shared_opening"]] = -1
        opponent = (
            model if torch.rand(1).item() < 0.5 else league[torch.randint(len(league), (1,)).item()]
        )
        rival = rollout(opponent, x, legal, measure, opening=opening)
        anchor = league[0].distribution(league[0].encode(x), legal)
    actor = rollout(model, x, legal, measure, opening=opening)
    left, _ = returns(actor.best, rival.best)
    advantage = leave_one_out(left, k)
    grad = -(advantage * actor.logp * actor.free).sum(1)
    kl = (actor.first.exp() * (actor.first - anchor)).sum(1)
    entropy = (actor.entropy * actor.free).sum(1) / actor.free.sum(1)
    loss = grad + cfg["kl"] * kl - cfg["entropy"] * entropy
    stats = dict(
        reward=left[:, 0].mean().item(),
        win=(actor.best[:, -1] > rival.best[:, -1]).float().mean().item(),
        final=actor.best[:, -1].mean().item(),
        rival=rival.best[:, -1].mean().item(),
        entropy=entropy.mean().item(),
        kl=kl.detach().mean().item(),
    )
    return loss.view(-1, k).mean(1), stats


def epoch(model, pool, opt, settings, league=None):
    tick = time.monotonic()
    sums = {}
    for ids in torch.randperm(len(pool)).split(settings["batch"]):
        opt.zero_grad(set_to_none=True)
        x, legal, table = pool.subset(ids)
        if league is None:
            loss = nominal_loss(model, x, legal, table, settings)
            stats = {}
        else:
            loss, stats = policy_loss(model, x, legal, table, settings, league)
        objective = (loss * pool.weight[ids]).mean()
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        for key, value in dict(
            **stats, loss=objective.detach().item(), grad_norm=norm.item()
        ).items():
            sums[key] = sums.get(key, 0) + len(ids) * value
    return dict(
        **{k: v / len(pool) for k, v in sums.items()},
        seconds=round(time.monotonic() - tick, 3),
        duels=0 if league is None else len(pool) * settings["trajectories"],
    )


@torch.no_grad()
def evaluate(model, pool, *, opening=None, feedback=True):
    traces = []
    solved = []
    actions = []
    for ids in torch.arange(len(pool)).split(128):
        x, legal, table = pool.subset(ids)
        trace = rollout(
            model,
            x,
            legal,
            lookup(table),
            greedy=True,
            feedback=feedback,
            opening=None if opening is None else opening[ids],
        )
        traces.append(trace.best)
        solved.append(trace.solved)
        actions.append(trace.moves)
    values = torch.cat(traces)
    success = torch.cat(solved)

    def describe(ids):
        w = pool.weight[ids]
        by_step = (values[ids] * w[:, None]).sum(0) / w.sum()
        feasible = (success[ids] * w[:, None]).sum(0) / w.sum()
        return dict(
            count=len(ids),
            best=by_step.tolist(),
            feasible=feasible.tolist(),
            area=by_step.mean().item(),
        )

    metrics = describe(torch.arange(len(pool)))
    labels = {}
    parts = {}
    for i, row in enumerate(pool.rows):
        labels.setdefault(row.task, []).append(i)
        parts.setdefault(f"{row.task}/{row.group}", []).append(i)
    metrics["tasks"] = {name: describe(ids) for name, ids in labels.items()}
    metrics["groups"] = {name: describe(ids) for name, ids in parts.items()}
    return metrics, torch.cat(actions)
