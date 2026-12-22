"""Sample simultaneous designer and stress choices from a measured payoff table."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as f

from nanollm.gears import joint_picker as jp
from nanollm.gears import joint_trials as jt


class Net(nn.Module):
    """Every option shares its feature map. The tester pools all eight options."""

    def __init__(self, *, tester=False, state=True):
        super().__init__()
        self.request = nn.Linear(len(jp.CONTEXT), jp.COMPACT)
        self.combine = nn.Linear(jp.COMPACT, jp.WIDTH, bias=False)
        self.item = nn.Linear(len(jp.FEATURES), jp.WIDTH)
        self.read = nn.Linear(jp.WIDTH * (2 if tester else 1), jp.COMPACT)
        self.output = nn.Linear(jp.COMPACT, 4 if tester else 1, bias=tester)
        self.state = nn.Linear(jp.HIDDEN, jp.COMPACT, bias=False) if state else None
        self.tester = tester

    def forward(self, request, hidden, choices):
        h = self.request(request)
        if self.state is not None:
            h = h + self.state(hidden)
        z = f.silu(self.item(choices) + self.combine(h.tanh())[:, None, :])
        if self.tester:
            z = torch.cat([z.mean(1), z.amax(1)], dim=1)
        scores = self.output(f.silu(self.read(z)))
        return scores if self.tester else scores.squeeze(-1)

    def export(self):
        return {
            key: value.detach().cpu().numpy().copy() for key, value in self.state_dict().items()
        }


@dataclass(frozen=True)
class Batch:
    x: tuple
    teacher: torch.Tensor
    utility: torch.Tensor
    payoffs: torch.Tensor
    arrays: tuple
    normalization: tuple
    target: np.ndarray

    @classmethod
    def build(cls, obs, credit, library, normalization):
        request, state, menu = obs.arrays(library)
        n = len(request)
        if credit.shape != (n, 8, 4):
            raise ValueError("Expected all four trials per program")
        center, scale = normalization
        x = tuple(
            torch.tensor(t, dtype=torch.float32) for t in (request, (state - center) * scale, menu)
        )
        u = jt.utility(credit)
        teacher = (u == u.max(1, keepdims=True)).astype(np.float32)
        teacher /= teacher.sum(1, keepdims=True)
        return cls(
            x,
            torch.from_numpy(teacher),
            torch.tensor(u, dtype=torch.float32),
            torch.tensor(jt.game(credit), dtype=torch.float32),
            (request, state, menu),
            normalization,
            u,
        )

    def size(self):
        return len(self.target)

    def select(self, idx):
        return tuple(t[idx] for t in self.x)

    def score(self, policy):
        """Choose checkpoints by the portable pure policy, including all tied actions."""
        role = "league" if policy.state is not None else "no_state"
        p = jp.forward(role, policy.export(), self.arrays, *self.normalization)
        moves = p.round(10).argmax(1)
        return float(self.target[np.arange(len(moves)), moves].mean())


def loss(scores, actions, reward, entropy, anchor=None, penalty=0.0):
    """REINFORCE with the other samples of this request as a baseline."""
    k = reward.shape[1]
    if actions.shape != reward.shape or k < 2 or reward.requires_grad:
        raise ValueError("Expected independent sampled returns without gradients")
    difference = (reward - reward.mean(1, keepdim=True)) * (k / (k - 1))
    logp = scores.log_softmax(1)
    result = -(difference * logp.gather(1, actions)).mean()
    p = logp.exp()
    result = result + entropy * (p * logp).sum(1).mean()
    if anchor is not None:
        result = result + penalty * (p * (logp - anchor)).sum(1).mean()
    return result


def draw(probs, k, gen):
    return torch.multinomial(probs, k, replacement=True, generator=gen)


@torch.no_grad()
def matches(game, design, test, hist_design, hist_test, samples, gen):
    """Share current games. Reuse stored probabilities for the two historical opponents."""
    if samples % 2 or samples < 2:
        raise ValueError("Play an even number of games")
    half = samples // 2
    a = draw(design.softmax(1), samples, gen)
    b = draw(test.softmax(1), samples, gen)
    old_a = draw(hist_design, half, gen)
    old_b = draw(hist_test, half, gen)
    opp_a = torch.cat((a[:, :half], old_a), 1)
    opp_b = torch.cat((b[:, :half], old_b), 1)
    i = torch.arange(len(game))[:, None]
    return a, b, game[i, a, opp_b], -game[i, opp_a, b]


def optimizer(net, cfg, phase):
    return torch.optim.AdamW(
        net.parameters(), lr=cfg["adamw_lr"][phase], weight_decay=cfg["weight_decay"], foreach=False
    )


def step(net, opt, objective, cfg):
    opt.zero_grad(set_to_none=True)
    objective.backward()
    nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"], error_if_nonfinite=True)
    opt.step()


def fit(train, valid, seed, cfg, *, state=True):
    """Run SFT once. The same initial policy and request sequence enter both continuations."""
    torch.manual_seed(seed)
    initial = Net(state=state)
    opts = optimizer(initial, cfg, "supervised")
    log = {}
    fitted = {}

    def batches(stage):
        gen = torch.Generator().manual_seed(seed + (0 if stage == "supervised" else 1))
        for i in range(1, cfg["updates"][stage] + 1):
            yield i, torch.randint(train.size(), (cfg["minibatch"],), generator=gen)

    def consider(method, i, designer, tester=None, diagnostics=None):
        history = log.setdefault(method, dict(history=[], selected=None, score=None))
        score = valid.score(designer)
        history["history"].append(
            dict(update=i, training=train.score(designer), validation=score, **(diagnostics or {}))
        )
        if history["score"] is None or score > history["score"]:
            history.update(selected=i, score=score)
            fitted[method] = deepcopy(designer)
            if tester is not None:
                fitted["tester" if state else "tester_no_state"] = deepcopy(tester)

    for i, idx in batches("supervised"):
        objective = f.cross_entropy(initial(*train.select(idx)), train.teacher[idx])
        step(initial, opts, objective, cfg)
        if not i % cfg["save_every"]:
            consider("supervised", i, initial)
    anchor = fitted["supervised"]
    with torch.no_grad():
        prior = anchor(*train.x).log_softmax(1)
    k = cfg["samples"]
    if cfg["history_fraction"] != 0.5 or cfg["tester_prior"] != "uniform":
        raise ValueError("Unexpected opponent mixture")
    for method in ("direct", "league") if state else ("no_state",):
        current = deepcopy(anchor)
        opt = optimizer(current, cfg, "reinforcement")
        gen = torch.Generator().manual_seed(seed + 2)
        adversarial = method != "direct"
        opponent = None
        if adversarial:
            opponent = Net(tester=True, state=state)
            rival = optimizer(opponent, cfg, "tester")
            hist_a = prior.exp()
            hist_b = torch.full((train.size(), 4), 0.25)
            history = 1
        total = 0.0
        other = 0.0
        for i, idx in batches("reinforcement"):
            x = train.select(idx)
            scores = current(*x)
            if adversarial:
                stresses = opponent(*x)
                a, b, r, s = matches(
                    train.payoffs[idx],
                    scores,
                    stresses,
                    hist_a[idx] / history,
                    hist_b[idx] / history,
                    k,
                    gen,
                )
                step(opponent, rival, loss(stresses, b, s, cfg["entropy"]), cfg)
                other += float(s.mean())
            else:
                a = draw(scores.detach().softmax(1), k, gen)
                r = train.utility[idx].gather(1, a)
            step(
                current, opt, loss(scores, a, r, cfg["entropy"], prior[idx], cfg["anchor_kl"]), cfg
            )
            total += float(r.mean())
            if not i % cfg["save_every"]:
                count = cfg["save_every"]
                diagnostics = {"mean_return": total / count}
                if adversarial:
                    diagnostics["mean_tester_return"] = other / count
                    diagnostics["historical_policies"] = history
                    with torch.no_grad():
                        hist_a = hist_a + current(*train.x).softmax(1)
                        hist_b = hist_b + opponent(*train.x).softmax(1)
                        history += 1
                consider(method, i, current, opponent, diagnostics)
                total = other = 0.0
    if not state:
        fitted.pop("supervised")
        log["no_state_supervised"] = log.pop("supervised")
    return {name: model.export() for name, model in fitted.items()}, log
