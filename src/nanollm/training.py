"""Calibration, supervised pretraining, and exact one-turn policy gradients against past selves."""

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from .catalog import catalog, split_for
from .dataset import TRACE_NAMES
from .features import ANGLES, bases, fit_interactions
from .game import GOALS, LOADS, Brief, score
from .geometry import Bearing
from .mechanics import metrics
from .policy import Policy, descriptors, targets


def read_scans(root: Path, split: str):
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown shaft split")
    table = pq.read_table(root / "bearings" / f"{split}.parquet", columns=["id", *TRACE_NAMES])
    scans = {
        Bearing.parse(r["id"]): np.stack([r[name] for name in TRACE_NAMES], axis=-1)
        for r in table.to_pylist()
    }
    if len(scans) != len(table) or set(scans) != set(catalog(split)):
        raise ValueError(f"Unexpected actions in {split}")
    return scans


@dataclass
class League:
    items: list
    briefs: list
    x: torch.Tensor
    y: torch.Tensor
    ix: torch.Tensor
    value: torch.Tensor
    ok: torch.Tensor
    cost: torch.Tensor
    load: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def build(cls, items, x, results, loads=LOADS):
        if len({split_for(a.shaft) for a in items}) != 1:
            raise ValueError("Never mix shaft splits in a league")
        groups = {}
        for i, a in enumerate(items):
            groups.setdefault(a.shaft, []).append(i)
        briefs = [Brief(s, load, g) for s in groups for load in loads for g in GOALS]
        shape = (len(briefs), max(map(len, groups.values())))
        ix = torch.full(shape, -1, dtype=torch.long)
        value = torch.full(shape, -float("inf"))
        ok = torch.zeros(shape, dtype=torch.bool)
        cost = torch.full(shape, float("inf"))
        for j, brief in enumerate(briefs):
            ids = groups[brief.shaft]
            outcomes = [score(brief, items[k], results[k]) for k in ids]
            ix[j, : len(ids)] = torch.tensor(ids)
            value[j, : len(ids)] = torch.tensor([s.value for s in outcomes])
            ok[j, : len(ids)] = torch.tensor([s.feasible for s in outcomes])
            cost[j, : len(ids)] = torch.tensor([s.cost for s in outcomes])
        y = torch.tensor(np.array([targets(r) for r in results]), dtype=torch.float32)
        load = torch.tensor([b.load_nn for b in briefs], dtype=torch.float32)[:, None].expand(shape)
        weight = torch.tensor([GOALS[b.goal] for b in briefs])[:, None].expand(shape)
        return cls(items, briefs, x, y, ix, value, ok, cost, load, weight)

    def logits(self, model, idx=slice(None)):
        ids = self.ix[idx]
        out = model(self.x[ids], self.load[idx], self.weight[idx])
        return out.masked_fill(ids < 0, -1e5)

    def ranks(self, actions):
        values = self.value.gather(1, actions[:, None])
        return 1 + (self.value > values).sum(1)

    def summary(self, actions):
        rows = torch.arange(len(actions))
        if torch.any(self.ix[rows, actions] < 0):
            raise ValueError("Selected a padded action")
        valid = self.ok[rows, actions]
        ranks = self.ranks(actions)
        regret = (
            self.cost[rows, actions] - self.cost.masked_fill(~self.ok, float("inf")).min(1).values
        )
        return {
            "feasible": valid.sum().item(),
            "tasks": len(valid),
            "optimal": (ranks == 1).sum().item(),
            "mean_rank": ranks.float().mean().item(),
            "feasible_cost_gap": regret[valid].mean().item() if valid.any() else None,
        }

    @torch.no_grad()
    def validate(self, model):
        return self.summary(self.logits(model).argmax(1))


def criterion(summary):
    """Validation-only selection. Prioritize supported loads, then mean rank."""
    return (-summary["feasible"], summary["mean_rank"])


def pretrain(model, train, valid, epochs=120):
    model.mean.copy_(train.x.mean(0))
    model.scale.copy_(train.x.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_loss = float("inf")
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        for i in torch.randperm(len(train.x)).split(128):
            _, y = model.encode(train.x[i])
            loss = F.smooth_l1_loss(y, train.y[i], beta=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            with torch.no_grad():
                _, y = model.encode(valid.x)
                val = F.smooth_l1_loss(y, valid.y, beta=0.05).item()
            history.append({"epoch": epoch, "validation_loss": val})
            if val < best_loss:
                best_loss = val
                best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return history


def self_play(model, train, valid, rounds=600):
    """Optimize E[win - loss] exactly over both categorical actions for sampled briefs.

    Store frozen behavior distributions rather than retaining a copy of every model.
    Only the current player gets gradients. The opponent sees the same legal action set.
    """
    opt = torch.optim.AdamW(
        [
            {"params": model.actor.parameters(), "lr": 0.003},
            {"params": model.encoder.parameters(), "lr": 0.000025},
            {"params": model.physics.parameters(), "lr": 0.000025},
        ]
    )
    # Comparisons are equivalent to game.duel, including ties and masked actions.
    val = train.value
    payoff = (val[:, :, None] > val[:, None, :]).float() - (
        val[:, :, None] < val[:, None, :]
    ).float()
    with torch.no_grad():
        temperature = 0.3
        prior = torch.log_softmax(train.logits(model) / temperature, 1)
        archive = [prior.exp()]
    history = []
    best = None
    best_key = None
    for step in range(1, rounds + 1):
        index = torch.randint(len(train.briefs), (48,))
        opponent = archive[random.randrange(len(archive))][index]
        reward = (payoff[index] @ opponent.unsqueeze(-1)).squeeze(-1)
        logits = train.logits(model, index)
        logp = torch.log_softmax(logits / temperature, dim=1)
        prob = logp.exp()
        # Anchor the new distribution to the supervised policy on each brief.
        objective = (prob * (reward - 0.20 * (logp - prior[index]))).sum(1).mean()
        # Keep the shared encoder calibrated while fine-tuning the policy.
        anchors = torch.randint(len(train.x), (128,))
        _, y = model.encode(train.x[anchors])
        loss = -objective + F.smooth_l1_loss(y, train.y[anchors], beta=0.05)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == rounds:
            with torch.no_grad():
                p = (train.logits(model) / temperature).softmax(1)
                archive.append(p)
                if len(archive) > 9:
                    archive.pop(1)
                stats = valid.validate(model)
                history.append(
                    {
                        "round": step,
                        "validation": stats,
                        "expected_vs_start": (p * (payoff @ archive[0].unsqueeze(-1)).squeeze(-1))
                        .sum(1)
                        .mean()
                        .item(),
                    }
                )
                key = criterion(stats)
                if best is None or key < best_key:
                    best_key = key
                    best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    return history


def prepare(train_scans, validation_scans, cache=None):
    geom = list(catalog())
    data = bases(geom, cache)
    index = {b: i for i, b in enumerate(geom)}
    train = list(train_scans)
    valid = list(validation_scans)
    if any(split_for(b.shaft) != "train" for b in train) or any(
        split_for(b.shaft) != "validation" for b in valid
    ):
        raise ValueError("Non-training scans in fit")
    x = data[[index[b] for b in train]]
    y = np.stack([train_scans[b][:, ANGLES, :] for b in train])
    w = fit_interactions(x, y)

    def league(items, scans):
        inputs = descriptors(items, data[[index[b] for b in items]], w)
        return League.build(items, inputs, [metrics(scans[b]) for b in items])

    return w, league(train, train_scans), league(valid, validation_scans)


def train(data: Path, dest: Path, cache: Path | None = None, seed=42, epochs=120, rounds=600):
    if epochs < 1 or rounds < 1:
        raise ValueError("Need at least one epoch and one round")
    sets = prepare(read_scans(data, "train"), read_scans(data, "validation"), cache)
    return fit(*sets, dest=dest, seed=seed, epochs=epochs, rounds=rounds)


def fit(coeff, training, validation, dest: Path, seed=42, epochs=120, rounds=600):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = Policy()
    model.coeff.copy_(torch.from_numpy(coeff))
    loss = pretrain(model, training, validation, epochs)
    model.save(dest / "supervised.safetensors")
    print("Supervised validation", validation.validate(model), flush=True)
    history = self_play(model, training, validation, rounds)
    model.save(dest / "model.safetensors")
    report = {
        "seed": seed,
        "epochs": epochs,
        "rounds": rounds,
        "training_designs": len(training.x),
        "validation_designs": len(validation.x),
        "training_briefs": len(training.briefs),
        "pretraining": loss,
        "self_play": history,
        "selected_epoch": min(loss, key=lambda r: r["validation_loss"])["epoch"],
        "selected_round": min(history, key=lambda r: criterion(r["validation"]))["round"],
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (dest / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Self-play validation",
        validation.validate(model),
        "round",
        report["selected_round"],
        flush=True,
    )
    return model
