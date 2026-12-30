"""Train a single-edit designer on ranked GPT-OSS observations.

The causal prefix is identical to Tooth Combinations. The normalization is
over 49 complete drawings. Both sides use residual logits in each live batch.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from atompile.fetch import atomic_json, digest

from . import combination_queries as query
from . import one_tooth_inputs as labels
from . import pattern_fit as r

a, fit, b, g = r.a, r.fit, labels.b, labels.game
REPORTS = {k: Path("reports/one-tooth-fit-" + k + ".json") for k in g.MODES}


def source():
    return {**r.source(), **b.a.modules(query, labels, g), __name__: digest(Path(__file__))}


def inputs(mode, pin, ck):
    rules = labels.settings()
    codec, batch, prefix, _ = query.checked("ranked", rules["markers"], rules["feedback"], ck)
    estimates, costs, targets = labels.training(pin)
    prior = g.prior(mode, estimates, 1)
    if len(batch.ids) != len(costs) or len(costs) != labels.N:
        raise ValueError("Wrong number of requests")
    plan = dict(
        protocol=labels.PIN,
        study=b.PIN,
        training=pin,
        order="ranked",
        mode=mode,
        costs=labels.stamp(costs),
        targets=labels.stamp(targets),
        estimates=labels.stamp(estimates),
        feedback=rules["feedback"],
        markers=rules["markers"],
        prefix_plan=prefix,
        source=source(),
    )
    return codec, batch, plan, targets, costs, prior


@dataclass(frozen=True)
class Games:
    states: fit.States
    targets: torch.Tensor
    measured: torch.Tensor
    offset: torch.Tensor


def logits(residual, offset):
    n = len(residual)
    if (
        residual.shape != (n, 64)
        or residual.dtype != torch.float32
        or offset.shape != (n, 49)
        or offset.dtype != torch.float64
    ):
        raise ValueError("Invalid single-repair scores")
    z = residual.double().reshape(n, 16, 4)
    return offset + F.pad((z[:, :, 1:] - z[:, :, :1]).flatten(1), (1, 0))


def losses(z, actual, anchor, opponent, cfg):
    n = len(z)
    if (
        z.shape != (n, 49)
        or anchor.shape != z.shape
        or z.dtype != torch.float64
        or actual.shape != (n, 49, 8)
        or actual.dtype != torch.int64
        or (opponent is not None and opponent.shape != (n, 8))
    ):
        raise ValueError("Unexpected single-repair loss inputs")
    lp = z.log_softmax(1)
    q = opponent.double() if opponent is not None else z.new_zeros((n, 8))
    lq = q.log_softmax(1)
    worst = actual.amax(2, keepdim=True)
    payoff = ((actual + worst) - 2 * worst[:, :1]).double() / (2 * g.c.DENOM * g.SCALE)
    design = (lp.exp()[:, :, None] * payoff).sum(1)
    cost = (design * lq.detach().exp()).sum(1)
    kl = (lp.exp() * (lp - anchor.detach().log_softmax(1))).sum(1)
    terms = dict(loss=cost + cfg["designer_kl"] * kl, reward=-cost.detach(), kl=kl.detach())
    if opponent is not None:
        challenge = (design.detach() * lq.exp()).sum(1)
        penalty = (lq.exp() * (lq + math.log(8))).sum(1)
        terms.update(
            tester_loss=-challenge + cfg["tester_kl"] * penalty, tester_kl=penalty.detach()
        )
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
            original = designer(*args)[:, :64]
            scores = [original.detach(), neutral]
            delta = original - neutral[:, :64]
            z = logits(delta, cases.offset[ix])
            if pre:
                if not e and not step and torch.count_nonzero(delta):
                    raise ValueError("Designer did not start from the frozen logits")
                terms = dict(loss=F.cross_entropy(z, cases.targets[ix], reduction="none"))
            else:
                q = None
                if duel:
                    raw = tester(*args)[:, 64:]
                    q = raw - neutral[:, 64:]
                    if not e and not step and torch.count_nonzero(q):
                        raise ValueError("Tester did not start uniform")
                    scores.append(raw.detach())
                terms = losses(z, cases.measured[ix], anchor[ix], q, cfg)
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
    maker, tester = r.Player(net, codec), r.Player(net, codec)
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
        ratings[role] = (z[:, 64:] if role == "tester" else z[:, :64]).contiguous().cpu()
        if role == "supervised":
            anchor = logits(z[:, :64] - neutral[:, :64], games.offset).detach()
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
    codec, batch, plan, targets, costs, prior = prepared
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate real directories")
    with r.league.lock(folder, verify=False), r.league.lock(saved, verify=True):
        dest = folder / "fit.json"
        if dest.exists() or any(k.is_symlink() for k in folder.iterdir()):
            raise ValueError("Complete or linked training run")
        r.cache.budget(folder, reserve, 64_000_000)
        r.league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = r.enc.read(saved, plan["prefix_plan"])
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = r.blocks.Weights(r.backbone.checkpoint("gpt-oss", ck))
            games = Games(
                fit.States(hidden.cuda(), batch.lengths.cuda()),
                torch.as_tensor(targets, device="cuda"),
                torch.as_tensor(costs, device="cuda"),
                torch.as_tensor(prior, device="cuda"),
            )
            start = time.monotonic()
            torch.manual_seed(r.SEEDS[0])
            base = r.Player(net, codec)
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
