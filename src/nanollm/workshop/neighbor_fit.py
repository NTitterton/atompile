"""Teach a GPT-OSS-120B adapter a bounded correction to a local tooth interaction rule."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from atompile import neighbor_panels as s
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import launch_fit as original

a, fit, game, enc = original.a, original.fit, original.game, original.enc
Player, reload_weights = original.Player, original.reload_weights
validation = original.validation
SEEDS = original.SEEDS
legal = original.legal
FIT = Path("reports/neighbor-fit.json")


def source():
    return {
        **original.source(),
        **enc.old.a.modules(original, s, s.model),
        __name__: digest(Path(__file__)),
    }


def inputs(pin, ck):
    cfg = s.settings()
    if (
        pin != cfg["sources"][str(enc.TOKENS)]
        or cfg["seeds"] != list(SEEDS)
        or cfg["teacher_temperature"] != 1
        or cfg["scale_starts"] != 0.5
        or cfg["max_correction_starts"] != 0.5
    ):
        raise ValueError("Different training recipe")
    codec, batch, ref, actions, payoff, ids = original.inputs(pin, ck)
    words, delta, _, _, folds = s.replay()
    gain = np.maximum(delta.sum(2), 0)
    if (
        not np.array_equal(original.columns(words), ids)
        or not np.array_equal(payoff, game.payoffs(delta))
        or not np.array_equal(gain[np.arange(len(words)), actions], gain.max(1))
    ):
        raise ValueError("The two reads of the training set disagree")
    info = dict(**ref)
    info.update(
        version="neighbor-training-1",
        source=source(),
        rules=s.PIN,
        reference=game.stamp(ref),
        development=digest(s.DEV),
        prior=game.stamp(folds.tolist()),
        teacher=game.stamp(gain.tolist()),
        reference_labels=ref["teacher"],
    )
    return codec, batch, info, actions, payoff, ids, folds, gain


@dataclass(frozen=True)
class Games:
    states: fit.States
    targets: torch.Tensor
    payoff: torch.Tensor
    ids: torch.Tensor
    prior: torch.Tensor

    def __len__(self):
        return len(self.states)


def adjusted(z, prior):
    """A one-pass lead cannot be reversed by the language model."""
    if (
        z.dtype != torch.float32
        or prior.dtype != torch.long
        or prior.shape != z.shape
        or z.shape != (len(z), game.ACTIONS)
    ):
        raise ValueError("Unexpected legal logits or fixed-point scores")
    return prior.double() * (2 / s.model.SCALE) + z.double().tanh()


def supervise(z, gain):
    if gain.shape != z.shape or gain.dtype != torch.long or z.dtype != torch.float64:
        raise ValueError("Expected gain count for each edit")
    return F.cross_entropy(z, F.softmax(gain.double(), dim=1), reduction="none")


def optimize(designer, cases, seed, phase, check, *, anchor=None, opponent=None, base=None):
    cfg = enc.settings()
    pre, duel = phase == "supervised", phase == "league"
    if (
        phase not in a.ARMS[:3]
        or (anchor is None) != pre
        or (opponent is not None) != duel
        or base is None
        or (not pre and anchor.shape != (len(cases), game.ACTIONS))
        or cases.targets.shape != (len(cases), game.ACTIONS)
        or cases.prior.shape != cases.targets.shape
        or cases.payoff.shape != (len(cases), game.ACTIONS, 8)
        or cases.ids.shape != (len(cases), game.ACTIONS)
        or cases.states.lengths.shape != (len(cases), 17)
    ):
        raise ValueError("Wrong schedule or missing games")
    players = [designer]
    opts = [fit.optimizer(designer, "supervised" if pre else "game")]
    if duel:
        players.append(opponent)
        opts.append(fit.optimizer(opponent, "tester"))
    device = cases.states.x.device
    history, trace = [], {}
    epochs = cfg["supervised_epochs" if pre else "game_epochs"]
    for e in range(epochs):
        plan = a.order(cfg, len(cases), seed, e, pre)
        recorded, gradients, metrics = [], [], []
        for step, batch in enumerate(plan):
            check()
            idx = torch.as_tensor(batch, device=device)
            args = cases.states.take(idx)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            # Recompute the frozen readout in precisely this mixture-of-experts batch.
            ids = cases.ids[idx]
            with torch.no_grad():
                neutral = base(*args)
                untrained = legal(neutral, ids)
            chosen = legal(designer(*args), ids)
            raw = chosen - untrained
            z = adjusted(raw, cases.prior[idx])
            parts = [chosen.detach(), untrained]
            if pre:
                if not e and not step and torch.count_nonzero(raw):
                    raise ValueError("Initial adapter changed the checkpoint")
                terms = {"loss": supervise(z, cases.targets[idx])}
            else:
                if duel:
                    test = opponent(*args)[:, 64:]
                    q = test - neutral[:, 64:]
                    if not e and not step and torch.count_nonzero(q):
                        raise ValueError("Unexpected initial tester")
                    parts.extend([test.detach(), neutral[:, 64:]])
                else:
                    q = z.new_zeros(len(z), 8)
                terms = original.objectives(z, cases.payoff[idx], anchor[idx], q, cfg)
                if not duel:
                    del terms["tester_loss"], terms["tester_kl"]
            loss = terms["loss"].mean()
            if duel:
                loss = loss + terms["tester_loss"].mean()
            loss.backward()
            norms = [
                torch.nn.utils.clip_grad_norm_(p.trained(), cfg["clip"], error_if_nonfinite=True)
                for p in players
            ]
            for opt in opts:
                opt.step()
            recorded.append(torch.cat(parts, 1))
            gradients.append(torch.stack(norms).detach())
            metrics.append(torch.stack(list(terms.values()), dim=1).detach())
        scores = torch.cat(recorded)
        rows = torch.cat(metrics)
        if not scores.isfinite().all() or not rows.isfinite().all():
            raise ValueError("Nonfinite scores or rewards")
        trace[f"{phase}.epoch{e}"] = scores.cpu()
        note = dict(
            epoch=e + 1,
            updates=len(plan),
            examples=len(scores),
            order=game.stamp(plan.tolist()),
            tokens=int((cases.states.lengths[:, -1] + 1).sum()),
            norms=torch.stack(gradients).double().mean(0).tolist(),
            **dict(zip(terms, rows.double().mean(0).tolist(), strict=True)),
        )
        history.append(note)
        print(seed, phase, note, flush=True)
    return history, trace


def confirm(folder, record, seed, training, activations):
    if (
        folder.is_symlink()
        or any(f.is_symlink() for f in folder.iterdir())
        or fit.read(folder / "receipt.json") != record
        or record["neighbor"] != source()
    ):
        raise ValueError("Unexpected seed files or model code")
    validation.validate_files(folder, record, seed, training=training, activations=activations)


def one_seed(root, net, codec, cases, seed, check, base, neutral, training, activations):
    folder = root / str(seed)
    if folder.is_symlink():
        raise ValueError("Unexpected seed path")
    folder.mkdir(mode=0o700, exist_ok=True)
    if any(f.is_symlink() for f in folder.iterdir()):
        raise ValueError("Invalid seed directory")
    receipt = folder / "receipt.json"
    if receipt.exists():
        record = fit.read(receipt)
        confirm(folder, record, seed, training, activations)
        return record
    torch.manual_seed(seed)
    designer, tester = Player(net, codec), Player(net, codec)
    history, trace, scores = {}, {}, {}
    anchor = None
    for phase in a.ARMS:
        path = folder / (phase + ".safetensors")
        if phase != "tester":
            if phase != "supervised":
                reload_weights(designer, folder / "supervised.safetensors")
            duel = phase == "league"
            history[phase], saved = optimize(
                designer,
                cases,
                seed,
                phase,
                check,
                anchor=anchor,
                opponent=tester if duel else None,
                base=base,
            )
            trace.update(saved)
        agent = tester if phase == "tester" else designer
        save(agent.weights(), path)
        reload_weights(agent, path)
        z, _ = fit.score(net, agent, cases.states, check)
        scores[phase] = (z[:, 64:] if phase == "tester" else z[:, :64]).contiguous().cpu()
        if phase == "supervised":
            anchor = adjusted(legal(z, cases.ids) - legal(neutral, cases.ids), cases.prior)
    save(trace, folder / "trace.safetensors")
    save(scores, folder / "scores.safetensors")
    files = {
        name + ".safetensors": digest(folder / (name + ".safetensors"))
        for name in (*a.ARMS, "trace", "scores")
    }
    record = dict(
        seed=seed,
        training=training,
        activations=activations,
        source=fit.source(),
        neighbor=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, record)
    confirm(folder, record, seed, training, activations)
    return record


def train(folder, data, saved, ck, *, guard=False, reserve=10):
    codec, batch, plan, _, raw, columns, prior, labels = data
    if (
        folder.is_symlink()
        or saved.is_symlink()
        or folder.resolve().is_relative_to(saved.resolve())
        or saved.resolve().is_relative_to(folder.resolve())
    ):
        raise ValueError("Use separate real cache and fit folders")
    with league.lock(folder, verify=False), league.lock(saved, verify=True):
        output = folder / "fit.json"
        if output.exists() or any(f.is_symlink() for f in folder.iterdir()):
            raise FileExistsError("Completed run or unexpected link")
        cache.budget(folder, reserve, 68_000_000)
        league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = enc.read(saved, plan["prefix_plan"])
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            cases = Games(
                fit.States(hidden.cuda(), batch.lengths.cuda()),
                torch.as_tensor(labels, device="cuda"),
                torch.as_tensor(raw, device="cuda"),
                torch.as_tensor(columns, device="cuda"),
                torch.as_tensor(prior, device="cuda"),
            )
            start = time.monotonic()
            torch.manual_seed(SEEDS[0])
            base = Player(net, codec)
            original, _ = fit.score(net, base, cases.states, check)
            path = folder / "base.safetensors"
            save({"base": original}, path)
            records = {}
            for seed in SEEDS:
                check(force=True)
                records[str(seed)] = one_seed(
                    folder,
                    net,
                    codec,
                    cases,
                    seed,
                    check,
                    base,
                    original,
                    plan["training"],
                    note["sha256"],
                )
            report = dict(
                **plan,
                prefix=note,
                base=digest(path),
                seeds=records,
                parameters=fit.PARAMETERS,
                resources=blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(output, report)
