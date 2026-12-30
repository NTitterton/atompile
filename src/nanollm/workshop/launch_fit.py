"""Train two GPT-OSS-120B players for one repair of an observed launch pattern."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import launch_prefix as enc
from . import pattern_fit as family
from . import shim_audit as validation

a, fit, game = family.a, enc.fit, enc.game
Player, reload_weights = family.Player, family.reload_weights
SEEDS = family.SEEDS
FIT = Path("reports/launch-fit.json")


def source():
    return {**enc.source(), **family.source(), __name__: digest(Path(__file__))}


def columns(words):
    """The 48 legal digits. Never include a no-op or a tester marker."""
    ids = []
    for word in words:
        ids.append([4 * (j // 3) + int(v[j // 3]) for j, v in enumerate(game.edits(word)[1:])])
    out = np.asarray(ids, dtype=np.int64)
    if not ids or out.shape != (len(words), game.ACTIONS) or (np.diff(out, axis=1) <= 0).any():
        raise ValueError("Wrong edit vocabulary")
    return out


def inputs(pin, ck):
    (panel, report, rows), codec, batch, spec = enc.checked(ck, "train", pin)
    if tuple(enc.settings()["seeds"]) != tuple(SEEDS):
        raise ValueError("Changed training seeds")
    delta = np.stack([game.changes(rows[i]) for i in game.panel_ids("train")])
    targets = np.array(report["teacher"], dtype=np.int64)
    payoff = game.payoffs(delta)
    ids = columns(panel["train"])
    if targets.shape != (len(batch.ids),) or ids.shape != (game.TRAIN, game.ACTIONS):
        raise ValueError("Wrong training panel")
    info = dict(
        rules=enc.io.PIN,
        plan=report["plan"],
        training=digest(enc.io.OUT["inputs"]),
        tokens=pin,
        archive=report["archive"],
        prefix_plan=spec,
        teacher=game.stamp(targets.tolist()),
        score=game.stamp(payoff.tolist()),
        columns=game.stamp(ids.tolist()),
        source=source(),
    )
    return codec, batch, info, targets, payoff, ids


@dataclass(frozen=True)
class Games:
    states: fit.States
    targets: torch.Tensor
    payoff: torch.Tensor
    ids: torch.Tensor

    def __len__(self):
        return len(self.states)


def legal(z, ids):
    if z.shape != (len(ids), 72) or ids.shape != (len(z), game.ACTIONS) or z.dtype != torch.float32:
        raise ValueError("Unexpected dimensions for GPT query scores")
    return z[:, :64].gather(1, ids)


def objectives(z, raw, anchor, q, cfg):
    """Optimize the exact mixed payoff. Each optimizer sees its own gradient only."""
    if (
        z.shape != (len(z), game.ACTIONS)
        or anchor.shape != z.shape
        or raw.shape != (len(z), game.ACTIONS, 8)
        or q.shape != (len(z), 8)
        or raw.dtype != torch.long
    ):
        raise ValueError("Invalid action, reward or tester dimensions")
    lp = F.log_softmax(z.double(), dim=1)
    lq = F.log_softmax(q.double(), dim=1)
    ref = F.log_softmax(anchor.detach().double(), dim=1)
    kl = (lp.exp() * (lp - ref)).sum(1)
    pressure = (lq.exp() * (lq + math.log(8))).sum(1)
    per_type = (lp.exp().unsqueeze(2) * raw.double()).sum(1) / 8
    expected = (per_type * lq.detach().exp()).sum(1)
    challenge = (per_type.detach() * lq.exp()).sum(1)
    return dict(
        loss=-expected + cfg["designer_kl"] * kl,
        tester_loss=challenge + cfg["tester_kl"] * pressure,
        reward=expected.detach(),
        kl=kl.detach(),
        tester_kl=pressure.detach(),
    )


def optimize(designer, cases, seed, phase, check, *, anchor=None, opponent=None, base=None):
    cfg = enc.settings()
    pre, duel = phase == "supervised", phase == "league"
    if (
        phase not in a.ARMS[:3]
        or (anchor is None) != pre
        or (opponent is not None) != duel
        or base is None
        or (not pre and anchor.shape != (len(cases), game.ACTIONS))
        or cases.targets.shape != (len(cases),)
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
                original = legal(neutral, ids)
            chosen = legal(designer(*args), ids)
            z = chosen - original
            parts = [chosen.detach(), original]
            if pre:
                if not e and not step and torch.count_nonzero(z):
                    raise ValueError("Initial adapter changed the checkpoint")
                terms = {"loss": F.cross_entropy(z.double(), cases.targets[idx], reduction="none")}
            else:
                if duel:
                    test = opponent(*args)[:, 64:]
                    q = test - neutral[:, 64:]
                    if not e and not step and torch.count_nonzero(q):
                        raise ValueError("Unexpected initial tester")
                    parts.extend([test.detach(), neutral[:, 64:]])
                else:
                    q = z.new_zeros(len(z), 8)
                terms = objectives(z, cases.payoff[idx], anchor[idx], q, cfg)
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
        or record["launch"] != source()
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
            anchor = legal(z, cases.ids) - legal(neutral, cases.ids)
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
        launch=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, record)
    confirm(folder, record, seed, training, activations)
    return record


def train(folder, data, saved, ck, *, guard=False, reserve=10):
    codec, batch, plan, labels, raw, columns = data
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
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
