"""Residual policies for five GPT-OSS placements, trained from full-cycle feedback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from nanollm.drive_game import ACTIONS
from nanollm.gears import screen
from nanollm.gears.cycle_game import COUNT, RULE, payoffs

from .learn import gradient_loss

DTYPE = torch.float64
OBS = len(screen.COLUMNS)
WIDTH = 2880


@dataclass(frozen=True)
class Observations:
    """No motion outcome is part of this input. The readout uses frozen pretrained states."""

    codes: torch.Tensor
    logp: torch.Tensor
    short: torch.Tensor
    hidden: torch.Tensor | None

    def __len__(self):
        return len(self.codes)

    def __post_init__(self):
        if (
            not len(self)
            or self.codes.shape != (len(self), COUNT)
            or self.codes.dtype != torch.long
            or self.codes.min() < 0
            or self.codes.max() >= len(ACTIONS)
            or not self.codes.sort(-1).values.diff().gt(0).all()
            or self.logp.shape != self.codes.shape
            or self.logp.max() > 0
            or self.logp.diff().max() > 1e-6
            or self.logp.exp().sum(1).max() > 1.00001
            or self.short.shape != (*self.codes.shape, OBS)
            or self.hidden is not None
            and self.hidden.shape != (len(self), WIDTH)
            or any(
                t is not None
                and (
                    t.dtype != DTYPE
                    or t.requires_grad
                    or not torch.isfinite(t).all()
                    or t.device.type != "cpu"
                )
                for t in (self.short, self.logp, self.hidden)
            )
            or self.codes.device.type != "cpu"
        ):
            raise ValueError("Invalid offline policy inputs")

    @classmethod
    def from_views(cls, views, hidden=None):
        if not views:
            raise ValueError("Need at least one request")
        return cls(
            torch.tensor([[ACTIONS.index(c) for c in v.codes] for v in views]),
            torch.tensor([v.logp for v in views], dtype=DTYPE),
            torch.tensor([v.short for v in views], dtype=DTYPE),
            None if hidden is None else hidden.to(dtype=DTYPE, device="cpu"),
        )


@dataclass(frozen=True)
class Prepared:
    codes: torch.Tensor
    offset: torch.Tensor
    metrics: torch.Tensor | None
    states: torch.Tensor | None

    def __getitem__(self, i):
        return Prepared(
            self.codes[i],
            self.offset[i],
            self.metrics[i] if self.metrics is not None else None,
            self.states[i] if self.states is not None else None,
        )


class Standardize(nn.Module):
    def __init__(self, width, clip):
        super().__init__()
        self.clip = clip
        self.register_buffer("center", torch.zeros(width, dtype=DTYPE))
        self.register_buffer("scale", torch.zeros(width, dtype=DTYPE))

    @torch.no_grad()
    def fit(self, values):
        if self.scale.any():
            raise ValueError("Normalizers may only be fitted once")
        std, mean = torch.std_mean(values.reshape(-1, len(self.center)), dim=0, correction=0)
        self.center.copy_(mean)
        self.scale.copy_(std.clamp_min(1e-6))

    def forward(self, values):
        if not self.scale.gt(0).all():
            raise RuntimeError("Fit the scaler on training data first")
        return ((values - self.center) / self.scale).clamp(-self.clip, self.clip)


class Policy(nn.Module):
    """Use one frozen short-run predictor, a shared nonlinear correction and/or an LM readout."""

    def __init__(self, branch, settings, weights, seed):
        super().__init__()
        if branch not in ("joint", "screen", "prompt") or settings["precision"] != "float64":
            raise ValueError("Unknown cycle policy")
        self.branch = branch
        self.cfg = settings
        self.state_model = None
        self.network = None
        with torch.random.fork_rng(devices=[]):
            # Parallel controls share all corresponding initial projections.
            if branch != "screen":
                torch.random.default_generator.manual_seed(seed)
                self.state_norm = Standardize(WIDTH, settings["clip"])
                k = settings["rank"]
                self.state_model = nn.Sequential(
                    nn.Linear(WIDTH, k, bias=False, dtype=DTYPE),
                    nn.Linear(k, len(ACTIONS), bias=False, dtype=DTYPE),
                )
                nn.init.zeros_(self.state_model[-1].weight)
            if branch != "prompt":
                torch.random.default_generator.manual_seed(seed + 1)
                dim = OBS + (2 if branch == "joint" else 0)
                self.feature_norm = Standardize(dim, settings["clip"])
                self.register_buffer("base", torch.tensor(screen.vector(weights), dtype=DTYPE))
                m = settings["hidden"]
                self.network = nn.Sequential(
                    nn.Linear(dim, m, dtype=DTYPE),
                    nn.Tanh(),
                    nn.Linear(m, 1, bias=False, dtype=DTYPE),
                )
                nn.init.zeros_(self.network[-1].weight)

    @torch.no_grad()
    def prepare(self, x, *, fit=False):
        gaps = x.logp - x.logp[:, :1]
        metrics, states = None, None
        if self.network is not None:
            z = x.short
            if self.branch == "joint":
                rank = torch.arange(COUNT, dtype=DTYPE).expand_as(gaps)
                z = torch.cat((z, rank.unsqueeze(-1), gaps.unsqueeze(-1)), dim=-1)
            if fit:
                self.feature_norm.fit(z)
            metrics = self.feature_norm(z)
            offset = self.cfg["screen_anchor"] * (x.short @ self.base)
        else:
            offset = self.cfg["prompt_anchor"] * gaps
        if self.state_model is not None:
            if x.hidden is None:
                raise ValueError("Missing GPT-OSS final states")
            if fit:
                self.state_norm.fit(x.hidden)
            states = self.state_norm(x.hidden)
        return Prepared(x.codes, offset, metrics, states)

    def forward(self, x):
        scores = x.offset
        if self.network is not None:
            scores = scores + self.network(x.metrics).squeeze(-1)
        if self.state_model is not None:
            scores = scores + self.state_model(x.states).gather(1, x.codes)
        return (scores / self.cfg["temperature"]).log_softmax(dim=1)

    def optimizer(self):
        groups = []
        for layer, key in [(self.network, "lr"), (self.state_model, "readout_lr")]:
            if layer is not None:
                groups.append(dict(params=layer.parameters(), lr=self.cfg[key]))
        return torch.optim.AdamW(groups, weight_decay=self.cfg["weight_decay"], foreach=False)


def generator(seed, offset):
    return torch.Generator(device="cpu").manual_seed(seed + offset)


class Feedback:
    """The only source of full-cycle signals. Convert a batch of fixed measurements once."""

    def __init__(self, delivery, cfg):
        if any(cfg[k] != v for k, v in RULE.items()) or np.ndim(delivery) != 3:
            raise ValueError("Not the frozen payoff or expected batch")
        self.cfg = cfg
        utility, scores = payoffs(delivery)
        self.value = torch.from_numpy(utility)
        self.duel = torch.from_numpy(scores)
        self.target = (self.value / cfg["supervision_temperature"]).softmax(1)

    @torch.no_grad()
    def sample(self, mode, idx, policy, history, actor_rng, rival_rng):
        n = self.cfg["group"]
        actions = torch.multinomial(policy.exp(), n, True, generator=actor_rng)
        if mode == "direct":
            return actions, self.value[idx].gather(1, actions), None, 0
        if mode != "duel" or not history:
            raise ValueError("Expected a duel and a frozen rival")
        # A current or a historical opponent is selected independently for each request.
        slot = torch.randint(len(history), (len(idx),), generator=rival_rng)
        past = torch.stack([p[idx] for p in history], dim=1)[torch.arange(len(idx)), slot]
        online = torch.rand(len(idx), 1, dtype=DTYPE, generator=rival_rng) < self.cfg["current"]
        rival = torch.where(online, policy, past)
        opponents = torch.multinomial(rival.exp(), n, True, generator=rival_rng)
        reward = self.duel[idx[:, None], actions, opponents]
        return actions, reward, opponents, int(online.sum())

    def imitation(self, idx, policy, reference):
        prob = policy.exp()
        ce = -(self.target[idx] * policy).sum(-1).mean()
        kl = (prob * (policy - reference)).sum(-1).mean()
        entropy = -(prob * policy).sum(-1).mean()
        return (
            ce + self.cfg["kl"] * kl - self.cfg["entropy"] * entropy,
            kl.detach(),
            entropy.detach(),
        )


def run(model, observations, feedback, objective, seed):
    """Exactly one shuffled pass per epoch. Use independent streams for order and both players."""
    cfg = model.cfg
    n = len(observations)
    if (
        objective not in ("duel", "direct", "imitate")
        or n != len(feedback.value)
        or feedback.cfg != cfg
        or n % cfg["batch"]
    ):
        raise ValueError("Incorrect cohort, objective or batch size")
    data = model.prepare(observations, fit=True)
    opt = model.optimizer()
    order, actor, rival = (generator(seed, j) for j in (2, 3, 4))
    with torch.no_grad():
        anchor = model(data).clone()
    history = [anchor]
    for epoch in range(1, cfg["epochs"] + 1):
        losses = []
        updates = current = won = tied = same = count = 0
        for ids in torch.randperm(n, generator=order).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            policy = model(data[ids])
            ref = anchor[ids]
            if objective == "imitate":
                loss, kl, entropy = feedback.imitation(ids, policy, ref)
            else:
                moves, reward, opponents, online = feedback.sample(
                    objective, ids, policy, history, actor, rival
                )
                loss, kl, entropy = gradient_loss(
                    policy, moves, reward, ref, cfg["kl"], cfg["entropy"]
                )
                if opponents is not None:
                    current += online
                    same += int((moves == opponents).sum())
                    count += reward.numel()
                    won += int((reward > 0).sum())
                    tied += int((reward == 0).sum())
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), cfg["max_norm"], error_if_nonfinite=True
            )
            opt.step()
            updates += 1
            losses.append(torch.stack([loss.detach(), kl, entropy, norm]))
        with torch.no_grad():
            new = model(data)
            if not torch.isfinite(new).all():
                raise ValueError("Invalid policy after update")
            history.append(new.clone())
            expected = (new.exp() * feedback.value).sum(1).mean()
            choices = new.argmax(1)
            actual = feedback.value[torch.arange(n), choices].mean()
            measurements = torch.stack(losses).mean(0)
        yield dict(
            epoch=epoch,
            updates=updates,
            duels=count,
            current_requests=current,
            wins=won,
            tied=tied,
            same=same,
            distinct_rival_epochs=epoch if count else 0,
            expected=float(expected),
            greedy=float(actual),
            changed=int((choices != anchor.argmax(1)).sum()),
            **dict(zip(("loss", "kl", "entropy", "grad_norm"), measurements.tolist(), strict=True)),
        )


def combine(probabilities):
    """Average seed probabilities and keep the earlier action for ties at ten decimals."""
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 3
        or min(p.shape) < 1
        or p.shape[-1] != COUNT
        or not np.isfinite(p).all()
        or (p < 0).any()
        or np.max(abs(p.sum(-1) - 1)) > 1e-10
    ):
        raise ValueError("Invalid choice probabilities")
    return np.round(p.mean(axis=0), 10).argmax(axis=-1)
