"""A joint 432-way GPT-OSS designer and its eight-way load tester.

Keep the same final block, optimizer, epoch accounting and same-batch frozen
reference as One Tooth. Give each legal pair a logit at a single marker.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from atompile.fetch import atomic_json, digest

from . import pair_trial_queries as query
from . import pattern_fit as r

labels = query.data
a, fit, b, g, N = r.a, r.fit, labels.b, labels.g, labels.N
REPORT = Path("reports/pair-trial-fit.json")


def source():
    return {**r.source(), **b.a.modules(query, labels, g), __name__: digest(Path(__file__))}


def combine(z):
    if z.ndim != 3 or z.shape[1:] != (17, 35) or z.dtype != torch.float32:
        raise ValueError("Expected 17 queries at 35 vocabulary rows")
    return torch.cat([z[:, :16, :27].flatten(1), z[:, 16, 27:]], 1)


class Player(fit.Player):
    """Interpret 10..36 at the start markers and 0..7 at the tester marker."""

    def __init__(self, net, codec):
        super().__init__(net, codec)
        ids = torch.tensor(query.vocabulary(codec))
        self.readout = net.tensor("lm_head.weight", rows=ids).float()

    def forward(self, hidden, positions):
        if positions.shape != (len(hidden), 17):
            raise ValueError("Expected one marker per tooth and one for the tester")
        states = fit.fit.head.suffix(self.layer, self.rotary, hidden, positions)
        return combine(self.score(states))


@dataclass(frozen=True)
class Prepared:
    codec: object
    batch: object
    plan: dict
    measured: np.ndarray
    targets: np.ndarray
    prior: np.ndarray
    incumbent: np.ndarray
    probes: list


def inputs(path, pin, markers, ck):
    actual = labels.training(path, pin)
    codec, batch, prefix = query.checked("train", markers, ck)
    probes = labels.feedback("train")
    measured, peak, targets, known = labels.arrays(actual, probes, b.t.excluded())
    tags = {
        k: labels.stamp(v)
        for k, v in (
            ("measurements", measured),
            ("targets", targets),
            ("predicted", peak),
            ("incumbent", known),
        )
    }
    note = b.sweep.verify_file(labels.TRAIN, pin)
    if any(note[k] != v for k, v in tags.items()) or len(batch.ids) != len(known):
        raise ValueError("Different targets, prior, or data order")
    plan = dict(
        protocol=labels.PIN,
        study=b.PIN,
        training=pin,
        **tags,
        feedback=prefix["feedback"],
        markers=markers,
        prefix_plan=prefix,
        source=source(),
    )
    return Prepared(codec, batch, plan, measured, targets, g.prior(peak, 1), known, probes)


@dataclass(frozen=True)
class Games:
    states: fit.States
    targets: torch.Tensor
    gain: torch.Tensor
    offset: torch.Tensor


def logits(residual, offset):
    n = len(residual)
    if (
        residual.shape != (n, N)
        or residual.dtype != torch.float32
        or offset.shape != (n, N)
        or offset.dtype != torch.float64
    ):
        raise ValueError("Expected a score for each joint decision")
    return residual.double() + offset


def losses(z, gain, anchor, opponent, cfg):
    """Maximize fallback-protected improvement, minimize it as the tester."""
    n = len(z)
    if (
        z.shape != (n, N)
        or z.dtype != torch.float64
        or gain.shape != (n, N, 8)
        or gain.dtype != torch.int64
        or anchor.shape != z.shape
        or (opponent is not None and opponent.shape != (n, 8))
    ):
        raise ValueError("Invalid trial game")
    lp = z.log_softmax(1)
    raw = opponent.double() if opponent is not None else z.new_zeros((n, 8))
    lq = raw.log_softmax(1)
    payoff = gain.double() / (2 * g.c.DENOM * g.SCALE)
    by_load = (lp.exp()[:, :, None] * payoff).sum(1)
    gain_value = (by_load * lq.detach().exp()).sum(1)
    kl = (lp.exp() * (lp - anchor.detach().log_softmax(1))).sum(1)
    terms = dict(
        loss=-gain_value + cfg["designer_kl"] * kl, reward=gain_value.detach(), kl=kl.detach()
    )
    if opponent is not None:
        challenge = (by_load.detach() * lq.exp()).sum(1)
        penalty = (lq.exp() * (lq + math.log(8))).sum(1)
        terms.update(tester_loss=challenge + cfg["tester_kl"] * penalty, tester_kl=penalty.detach())
    return terms


def optimize(designer, base, cases, seed, phase, check, anchor=None, tester=None):
    cfg = r.enc.settings()
    pre = phase == "supervised"
    duel = phase == "league"
    if phase not in a.ARMS[:3] or pre != (anchor is None) or duel != (tester is not None):
        raise ValueError("Wrong phase or opponent")
    players = [designer]
    opts = [fit.optimizer(designer, "supervised" if pre else "game")]
    if duel:
        players.append(tester)
        opts.append(fit.optimizer(tester, "tester"))
    device = cases.offset.device
    history, trace = [], {}
    n = len(cases.states)
    for e in range(cfg["supervised_epochs" if pre else "game_epochs"]):
        plan = a.order(cfg, n, seed, e, pre)
        saved, norms, stats = [], [], []
        for step, idx in enumerate(plan):
            check()
            ix = torch.as_tensor(idx, device=device)
            args = cases.states.take(ix)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                neutral = base(*args)
            original = designer(*args)[:, :N]
            scores = [original.detach(), neutral]
            delta = original - neutral[:, :N]
            z = logits(delta, cases.offset[ix])
            if pre:
                if not e and not step and torch.count_nonzero(delta):
                    raise ValueError("Designer did not start from the frozen logits")
                terms = dict(loss=F.cross_entropy(z, cases.targets[ix], reduction="none"))
            else:
                q = None
                if duel:
                    raw = tester(*args)[:, N:]
                    q = raw - neutral[:, N:]
                    if not e and not step and torch.count_nonzero(q):
                        raise ValueError("Tester did not start uniform")
                    scores.append(raw.detach())
                terms = losses(z, cases.gain[ix], anchor[ix], q, cfg)
            loss = terms["loss"].mean()
            if duel:
                loss = loss + terms["tester_loss"].mean()
            loss.backward()
            norms.append(
                torch.stack(
                    [
                        torch.nn.utils.clip_grad_norm_(
                            p.trained(), cfg["clip"], error_if_nonfinite=True
                        )
                        for p in players
                    ]
                ).detach()
            )
            for opt in opts:
                opt.step()
            saved.append(torch.cat(scores, 1))
            stats.append(torch.stack(list(terms.values()), 1).detach())
        rows = torch.cat(saved)
        metrics = torch.cat(stats)
        if not rows.isfinite().all() or not metrics.isfinite().all():
            raise ValueError("Invalid training values")
        trace[f"{phase}.epoch{e}"] = rows.cpu()
        item = dict(
            epoch=e + 1,
            updates=len(plan),
            examples=n,
            order=b.a.stamp(plan.tolist()),
            tokens=int((cases.states.lengths[:, -1] + 1).sum()),
            norms=torch.stack(norms).double().mean(0).tolist(),
            **dict(zip(terms, metrics.mean(0).tolist(), strict=True)),
        )
        history.append(item)
        print(seed, phase, item, flush=True)
    return history, trace


def confirm(path, record, seed, plan, activations):
    r.confirm(path, record, seed, plan["training"], activations)
    if record["experiment"] != b.a.stamp(plan):
        raise ValueError("Inconsistent design task")


def one_seed(folder, net, codec, games, seed, check, base, neutral, plan, activations):
    path = folder / str(seed)
    if path.is_symlink():
        raise ValueError("Unexpected link")
    path.mkdir(mode=0o700, exist_ok=True)
    if any(f.is_symlink() for f in path.iterdir()):
        raise ValueError("Unexpected link in training directory")
    receipt = path / "receipt.json"
    if receipt.exists():
        row = fit.read(receipt)
        confirm(path, row, seed, plan, activations)
        return row
    torch.manual_seed(seed)
    maker, tester = Player(net, codec), Player(net, codec)
    anchor = None
    trace, histories, ratings = {}, {}, {}
    for role in a.ARMS:
        if role != "tester":
            if role != "supervised":
                r.reload_weights(maker, path / "supervised.safetensors")
            histories[role], record = optimize(
                maker, base, games, seed, role, check, anchor, tester if role == "league" else None
            )
            trace.update(record)
        agent = tester if role == "tester" else maker
        target = path / (role + ".safetensors")
        r.save(agent.weights(), target)
        r.reload_weights(agent, target)
        z, _ = fit.score(net, agent, games.states, check)
        ratings[role] = (z[:, N:] if role == "tester" else z[:, :N]).contiguous().cpu()
        if role == "supervised":
            anchor = logits(z[:, :N] - neutral[:, :N], games.offset).detach()
    r.save(trace, path / "trace.safetensors")
    r.save(ratings, path / "scores.safetensors")
    files = {
        key + ".safetensors": digest(path / (key + ".safetensors"))
        for key in (*a.ARMS, "scores", "trace")
    }
    row = dict(
        seed=seed,
        training=plan["training"],
        activations=activations,
        experiment=b.a.stamp(plan),
        source=fit.source(),
        pattern=r.source(),
        history=histories,
        files=files,
    )
    atomic_json(receipt, row)
    confirm(path, row, seed, plan, activations)
    return row


def train(folder, prepared, saved, ck, *, guard, reserve):
    codec, batch, plan = prepared.codec, prepared.batch, prepared.plan
    targets, prior = prepared.targets, prepared.prior
    gains = g.gains(prepared.measured, prepared.incumbent)
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate real directories")
    with r.league.lock(folder, verify=False), r.league.lock(saved, verify=True):
        dest = folder / "fit.json"
        if dest.exists() or any(k.is_symlink() for k in folder.iterdir()):
            raise ValueError("Complete or linked training run")
        r.cache.budget(folder, reserve, 245_000_000)
        r.league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = r.enc.read(saved, plan["prefix_plan"])
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            games = Games(
                fit.States(hidden.cuda(), batch.lengths.cuda()),
                torch.as_tensor(targets, device="cuda"),
                torch.as_tensor(gains, device="cuda"),
                torch.as_tensor(prior, device="cuda"),
            )
            start = time.monotonic()
            torch.manual_seed(r.SEEDS[0])
            base = Player(net, codec)
            neutral, _ = fit.score(net, base, games.states, check)
            file = folder / "base.safetensors"
            r.save({"base": neutral}, file)
            runs = {}
            for s in r.SEEDS:
                check(force=True)
                runs[str(s)] = one_seed(
                    folder, net, codec, games, s, check, base, neutral, plan, note["sha256"]
                )
            final = dict(
                **plan,
                prefix=note,
                base=digest(file),
                seeds=runs,
                parameters=fit.PARAMETERS,
                resources=r.blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(dest, final)
