"""Learn complete adaptive searches with a final reward on the committed position."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nanollm.gears import coordinate_inputs as coord
from nanollm.gears import probe_game as pg
from nanollm.gears import turn_arrays as ta

from .turn_policy import generator

MASK = -1.0e9


class Designer(nn.Module):
    """The network accepts a public brief, then *one* measured move at a time."""

    def __init__(self, mode, seed, width=32):
        super().__init__()
        if mode not in pg.MODES:
            raise ValueError("Unknown player")
        self.mode = mode
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.request = nn.Linear(len(coord.REQUEST_FEATURES), width)
            self.move = nn.Linear(len(coord.MOVE_FEATURES), width, bias=False)
            self.separation = nn.Linear(len(coord.MOVE_FEATURES) * 2, width, bias=False)
            self.observe = nn.Linear(pg.WIDTH, width)
            self.accept = nn.Linear(pg.WIDTH, width)

            def head():
                h = nn.Sequential(
                    nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1, bias=False)
                )
                nn.init.zeros_(h[-1].weight)
                return h

            self.query = head()
            self.keep = head()
            self.language = None
            if mode == "joint":
                self.language = nn.Linear(ta.WIDTH, width, bias=False)
                self.register_buffer("center", torch.zeros(ta.WIDTH))
                self.register_buffer("rms", torch.zeros(1))

    @torch.no_grad()
    def fit_scale(self, x, floor):
        if any(q["cohort"] != "train" for q in x.questions):
            raise ValueError("Fit normalization only on supervision inputs")
        if self.language is None:
            return
        if self.rms.item() != 0 or x.hidden is None:
            raise ValueError("Missing states or repeated fit")
        h = torch.tensor(x.hidden, dtype=torch.float64)
        self.center.copy_(h.mean(0).float())
        self.rms.fill_(max(floor, float((h - self.center.double()).square().mean().sqrt())))

    def encode(self, context, moves, hidden=None):
        v = self.request(context)
        if self.language is not None:
            if hidden is None or self.rms.item() <= 0:
                raise ValueError("Missing GPT-OSS inputs or normalization")
            v = v + self.language((hidden - self.center) / self.rms)
        elif hidden is not None:
            raise ValueError("The geometry control cannot read prompt states")
        return self.move(moves) + v[:, None, :]

    def feedback(self, position, observed):
        relative = torch.cat([position, position.abs()], dim=-1)
        return F.silu(self.separation(relative) + self.observe(observed)[:, None, :])

    def select(self, positions, signals):
        return self.keep(positions + self.accept(signals)).squeeze(-1)


class Simulator:
    """Keep the bank of short answers outside the policy and outside full-cycle grading."""

    def __init__(self, x, mode):
        self.request = torch.tensor(x.request)
        self.moves = torch.tensor(x.moves)
        self._signals = torch.from_numpy(x.signals)
        self.hidden = None
        if mode == "joint":
            if x.hidden is None:
                raise ValueError("The joint player needs prompt states")
            self.hidden = torch.tensor(x.hidden)
        self.mode = mode

    def encode(self, network, ids):
        if network.mode != self.mode:
            raise ValueError("Changed information set")
        return network.encode(
            self.request[ids], self.moves[ids], None if self.hidden is None else self.hidden[ids]
        )

    def show(self, ids, actions):
        if ids.shape != actions.shape or ids.ndim != 1:
            raise ValueError("Reveal exactly one reading per history")
        return self._signals[ids, actions]


@dataclass(frozen=True)
class Trace:
    """The first five actions are codes by menu index. The sixth is an index in the five."""

    actions: torch.Tensor
    slot: torch.Tensor
    logp: tuple[torch.Tensor, ...]

    @property
    def winner(self):
        return self.actions.gather(1, self.slot[:, None]).squeeze(-1)

    @property
    def sequence(self):
        return torch.cat([self.actions, self.slot[:, None]], dim=1)

    def chosen_logp(self):
        return sum(
            dist.gather(1, k[:, None]).squeeze(-1)
            for dist, k in zip(self.logp, self.sequence.T, strict=True)
        )

    def entropy(self):
        return -sum((lp.exp() * lp).sum(-1) for lp in self.logp)

    def kl(self, ref):
        if not torch.equal(self.sequence, ref.sequence):
            raise ValueError("KL needs the same five histories and final choice")
        return sum((a.exp() * (a - b)).sum(-1) for a, b in zip(self.logp, ref.logp, strict=True))


def rollout(model, sim, ids, *, stream=None, explore=0.0, replay=None):
    """Sample a complete history or score the given trace for an independent anchor."""
    if (
        (
            replay is not None
            and (stream is not None or explore or replay.shape != (len(ids), pg.CALLS + 1))
        )
        or not 0 <= explore <= 1
        or (explore and stream is None)
    ):
        raise ValueError("Choose a rollout or a fixed history")
    base = sim.encode(model, ids)
    moves = sim.moves[ids]
    mask = torch.zeros(len(ids), ta.N, dtype=torch.bool)
    idx = torch.arange(len(ids))
    total = None
    selections = []
    received = []
    probs = []

    def choose(logits, blocked=None):
        j = len(probs)
        dist = F.log_softmax(
            logits if blocked is None else logits.masked_fill(blocked, MASK), dim=-1
        )
        probs.append(dist)
        if replay is not None:
            k = replay[:, j]
            if (
                k.dtype != torch.long
                or (k < 0).any()
                or (k >= logits.shape[1]).any()
                or (blocked is not None and blocked[idx, k].any())
            ):
                raise ValueError("Invalid replay action")
            return k
        if stream is None:
            return (
                logits.masked_fill(blocked, MASK).argmax(-1)
                if blocked is not None
                else logits.argmax(-1)
            )
        sample = dist.detach().exp()
        if explore and blocked is not None:
            sample = (1 - explore) * sample + explore * (~blocked).float() / (ta.N - j)
        return torch.multinomial(sample, 1, generator=stream).squeeze(-1)

    for step in range(pg.CALLS):
        context = base if step == 0 else base + total / step
        k = choose(model.query(context).squeeze(-1), mask)
        mask = mask.scatter(1, k[:, None], True)
        signal = sim.show(ids, k)
        selections.append(k)
        received.append(signal)
        if step + 1 < pg.CALLS:
            effect = model.feedback(moves - moves[idx, k][:, None, :], signal)
            total = effect if total is None else total + effect
    tested = torch.stack(selections, dim=1)
    observed = torch.stack(received, dim=1)
    logits = model.select(base[idx[:, None], tested], observed)
    return Trace(tested, choose(logits), tuple(probs))


def distill(trace, utility, temperature):
    """Match the teacher over untried moves, then on the five measured moves."""
    raw = utility / temperature
    mask = torch.zeros_like(raw, dtype=torch.bool)
    items = []
    for lp, k in zip(trace.logp[:-1], trace.actions.T, strict=True):
        teacher = raw.masked_fill(mask, MASK).softmax(-1)
        items.append(-(teacher * lp).sum(-1))
        mask = mask.scatter(1, k[:, None], True)
    selected = raw.gather(1, trace.actions).softmax(-1)
    items.append(-(trace.logp[-1] * selected).sum(-1))
    return torch.stack(items).mean()


def advantage(rewards, group):
    if group < 2 or rewards.ndim != 1 or len(rewards) % group:
        raise ValueError("Use a group of independent searches for each request")
    grouped = rewards.reshape(-1, group)
    return ((group * grouped - grouped.sum(1, keepdim=True)) / (group - 1)).reshape(-1)


def frozen(model):
    return copy.deepcopy(model).eval().requires_grad_(False)


def train(model, x, game, cfg, stage, seed):
    """Train on supervision or play only. Never load a validation or test trajectory."""
    sft = stage == "supervised"
    league = stage == "league"
    role = "train" if sft else "play"
    x.training(game, role)
    opt = cfg["fit"]
    batch = opt["batch"]
    group = 1 if sft else opt["group"]
    if stage not in pg.STAGES or len(x) % batch or opt["clip"] != 1 or (not sft and group < 2):
        raise ValueError("Wrong fit stage, group size or batch")
    if sft:
        model.fit_scale(x, opt["normalization_floor"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt["supervised_lr" if sft else "rl_lr"],
        weight_decay=opt["decay"],
        foreach=False,
    )
    sim = Simulator(x, model.mode)
    teacher = torch.tensor(ta.utility(game.delivery), dtype=torch.float32) if sft else None
    archive = [] if sft else [frozen(model)]
    order = generator(seed, 1 if sft else 2)
    actor = generator(seed, 3)
    rival = generator(seed, 4)
    history = generator(seed, 5)
    for epoch in range(1, opt["epochs"] + 1):
        records = []
        live = 0
        for prompts in torch.randperm(len(x), generator=order).split(batch):
            ids = prompts.repeat_interleave(group)
            trace = rollout(model, sim, ids, stream=actor, explore=opt["explore"] if sft else 0)
            deliveries = game.delivery[ids.numpy(), trace.winner.numpy()]
            utility = ta.utility(deliveries)
            entropy = trace.entropy()
            if sft:
                loss = distill(trace, teacher[ids], opt["temperature"])
                kl = 0.0
                reward = utility
            else:
                with torch.no_grad():
                    anchor = rollout(archive[0], sim, ids, replay=trace.sequence)
                    if league:
                        current = torch.rand((), generator=history).item() < opt["current"]
                        live += len(ids) * current
                        opponent = (
                            model
                            if current
                            else archive[int(torch.randint(len(archive), (), generator=history))]
                        )
                        rival_trace = rollout(opponent, sim, ids, stream=rival)
                        rival_deliveries = game.delivery[ids.numpy(), rival_trace.winner.numpy()]
                        reward = ta.duel(deliveries, rival_deliveries)
                    else:
                        reward = utility
                    gains = advantage(torch.tensor(reward, dtype=torch.float32), group)
                deviation = trace.kl(anchor)
                loss = (
                    -gains * trace.chosen_logp() + opt["kl"] * deviation - opt["entropy"] * entropy
                ).mean()
                kl = deviation.detach().mean().item()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), opt["clip"], error_if_nonfinite=True
            )
            optimizer.step()
            records.append(
                (
                    loss.item(),
                    float(norm),
                    kl,
                    entropy.detach().mean().item(),
                    float(utility.mean()),
                    float(reward.mean()),
                    float(deliveries.mean()),
                )
            )
        if league:
            archive.append(frozen(model))
        if not np.isfinite(records).all():
            raise ValueError("Non-finite training values")
        keys = ("loss", "gradient", "kl", "entropy", "utility", "reward", "delivery")
        searches = len(x) * group
        if any(v[3] > 6 * math.log(ta.N) for v in records):
            raise ValueError("Impossible search entropy")
        yield dict(
            epoch=epoch,
            updates=len(records),
            searches=searches,
            probes=pg.CALLS * searches,
            duels=searches if league else 0,
            current=live,
            **dict(zip(keys, np.mean(records, 0).tolist(), strict=True)),
        )
