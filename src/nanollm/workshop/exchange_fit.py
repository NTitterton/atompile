"""Supervise and then play every legal exchange against an eight-way opponent."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import exchange_jobs as jobs
from . import exchange_prefix as enc
from . import exchange_reward as game
from . import shim_audit as validation

a, fit = game.a, enc.fit
api, t = enc.api, game.t
SEEDS = t.SEEDS
FIT = jobs.FIT
WIDTH = a.WIDTH


def source():
    return {
        **jobs.sources(),
        **enc.sources(),
        **fit.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (game, a, validation, league)},
        __name__: digest(Path(__file__)),
    }


class Player(fit.Player):
    """The tester needs only the final query. The designer reads every endpoint."""

    def forward(self, hidden, positions, *, attack=False):
        if positions.shape != (len(hidden), enc.COUNT) or type(attack) is not bool:
            raise ValueError("One query per chain and one tester required")
        selected = positions[:, -1:] if attack else positions[:, :WIDTH]
        states = fit.fit.head.suffix(self.layer, self.rotary, hidden, selected)
        z = self.score(states)
        if attack:
            return z[:, 0, 6:]
        return (z[:, :, 0] - z[:, :, 1]).masked_fill(selected == 0, 0)


@torch.no_grad()
def score(agent, states, check, *, role, chunk):
    if role not in ("base", *t.ARMS) or chunk not in (1, enc.CHUNK):
        raise ValueError("Unknown scoring schedule")
    out = []
    for i in range(0, len(states), chunk):
        check()
        sample = states.take(slice(i, i + chunk))
        pieces = []
        if role != "tester":
            pieces.append(agent(*sample))
        if role in ("tester", "base"):
            pieces.append(agent(*sample, attack=True))
        out.append(torch.cat(pieces, 1))
    x = torch.cat(out)
    if not x.isfinite().all() or x.dtype != torch.float32:
        raise ValueError("Nonfinite action readout")
    return x


def inputs(root, plan, token_pin, training, ck):
    codec, batch, stamp = enc.checked("train", ck, plan, token_pin)
    examples = jobs.load(root, "train", training, plan)
    rows = [r for _, r, _ in examples]
    gains = [y for _, _, y in examples]
    if len(batch.ids) != len(rows):
        raise ValueError("Missing requests")
    header = dict(
        protocol=api.SPEC,
        inventory=plan,
        training=training,
        tokens=token_pin,
        ids=api.fingerprint([r["id"] for r in rows]),
        prefix_plan=stamp,
        source=source(),
    )
    return codec, batch, header, rows, gains


@dataclass(frozen=True)
class Cases:
    states: fit.States
    games: game.Games

    def __len__(self):
        return len(self.states)


def optimize(designer, cases, seed, phase, check, *, anchor=None, opponent=None, base=None):
    cfg = enc.settings()
    pre, duel = phase == "supervised", phase == "league"
    if (
        phase not in t.ARMS[:3]
        or (anchor is None) != pre
        or (opponent is not None) != duel
        or (base is not None) != duel
        or (not pre and anchor.shape != (len(cases), WIDTH))
        or len(cases.states) != len(cases.games)
        or cases.states.lengths.shape != (len(cases), enc.COUNT)
    ):
        raise ValueError("Inconsistent optimization inputs")
    players = [designer]
    opts = [fit.optimizer(designer, "supervised" if pre else "game")]
    if duel:
        players.append(opponent)
        opts.append(fit.optimizer(opponent, "tester"))
    device = cases.states.x.device
    use = cases.games.active if pre else np.arange(len(cases))
    count = int((cases.states.lengths[use, -1] + 1).sum())
    history, trace = [], {}
    for epoch in range(cfg["supervised_epochs" if pre else "game_epochs"]):
        batches = a.split(use, seed, epoch, pre, cfg)
        record, gradients, metrics = [], [], []
        for step, batch in enumerate(batches):
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            for k in range(0, len(batch), enc.CHUNK):
                check()
                idx = torch.as_tensor(batch[k : k + enc.CHUNK], device=device)
                inputs = cases.states.take(idx)
                chosen = cases.games.take(idx)
                z = designer(*inputs)
                parts = [z.detach()]
                if pre:
                    terms = dict(loss=game.teacher(z, chosen))
                else:
                    if duel:
                        with torch.no_grad():
                            neutral = base(*inputs, attack=True)
                        q = opponent(*inputs, attack=True) - neutral
                        if not epoch and not step and torch.count_nonzero(q):
                            raise ValueError("Tester did not begin at the base")
                        parts.extend([q.detach(), neutral])
                    else:
                        q = z.new_zeros(len(z), 8)
                    terms = game.objectives(z, chosen, anchor[idx], q, cfg)
                    if not duel:
                        del terms["tester_loss"], terms["tester_kl"]
                loss = terms["loss"].sum()
                if duel:
                    loss = loss + terms["tester_loss"].sum()
                (loss / len(batch)).backward()
                record.append(torch.cat(parts, dim=1))
                metrics.append(torch.stack(list(terms.values()), dim=1).detach())
            norms = [
                torch.nn.utils.clip_grad_norm_(p.trained(), cfg["clip"], error_if_nonfinite=True)
                for p in players
            ]
            for opt in opts:
                opt.step()
            gradients.append(torch.stack(norms).detach())
        scores = torch.cat(record)
        values = torch.cat(metrics)
        if not scores.isfinite().all() or not values.isfinite().all():
            raise ValueError("Nonfinite training values")
        trace[f"{phase}.epoch{epoch}"] = scores.cpu()
        note = dict(
            epoch=epoch + 1,
            updates=len(batches),
            examples=len(scores),
            order=api.fingerprint([v.tolist() for v in batches]),
            tokens=count,
            norms=torch.stack(gradients).double().mean(0).tolist(),
            **dict(zip(terms, values.double().mean(0).tolist(), strict=True)),
        )
        history.append(note)
        print(seed, phase, note, flush=True)
    return history, trace


def reload_weights(agent, path):
    data = fit.fit.reader(path)
    agent.use(data)
    if any(not torch.equal(x, data[k]) for k, x in agent.weights().items()):
        raise ValueError("Different weights after loading")


def confirm(folder, record, seed, training, activations):
    if (
        folder.is_symlink()
        or any(f.is_symlink() for f in folder.iterdir())
        or fit.read(folder / "receipt.json") != record
        or record["exchange"] != source()
    ):
        raise ValueError("Unexpected seed files or model code")
    validation.validate_files(folder, record, seed, training=training, activations=activations)


def one_seed(root, net, codec, cases, seed, check, base, training, activations):
    folder = root / str(seed)
    if folder.is_symlink():
        raise ValueError("Unexpected seed path")
    folder.mkdir(mode=0o700, exist_ok=True)
    if any(f.is_symlink() for f in folder.iterdir()):
        raise ValueError("Unexpected seed file")
    receipt = folder / "receipt.json"
    if receipt.exists():
        record = fit.read(receipt)
        confirm(folder, record, seed, training, activations)
        return record
    torch.manual_seed(seed)
    designer, tester = Player(net, codec), Player(net, codec)
    history, trace, scores = {}, {}, {}
    anchor = None
    for phase in t.ARMS:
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
                base=base if duel else None,
            )
            trace.update(saved)
        agent = tester if phase == "tester" else designer
        save(agent.weights(), path)
        reload_weights(agent, path)
        z = score(agent, cases.states, check, role=phase, chunk=enc.CHUNK)
        scores[phase] = z.cpu()
        if phase == "supervised":
            anchor = z.detach()
    save(trace, folder / "trace.safetensors")
    save(scores, folder / "scores.safetensors")
    files = {
        name + ".safetensors": digest(folder / (name + ".safetensors"))
        for name in (*t.ARMS, "trace", "scores")
    }
    record = dict(
        seed=seed,
        training=training,
        activations=activations,
        source=fit.source(),
        exchange=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, record)
    confirm(folder, record, seed, training, activations)
    return record


def train(folder, data, saved, ck, *, guard=False, reserve=10):
    codec, batch, plan, rows, gains = data
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate prefix and fit folders")
    with league.lock(folder, verify=False), league.lock(saved, verify=True):
        output = folder / "fit.json"
        if output.exists() or any(f.is_symlink() for f in folder.iterdir()):
            raise FileExistsError("Completed run or unexpected link")
        cache.budget(folder, reserve, 112_000_000)
        league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = enc.read(saved, plan["prefix_plan"])
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            cases = Cases(
                fit.States(hidden.cuda(), batch.lengths.cuda()), game.pack(rows, gains, "cuda")
            )
            start = time.monotonic()
            torch.manual_seed(SEEDS[0])
            base = Player(net, codec)
            original = score(base, cases.states, check, role="base", chunk=enc.CHUNK)
            path = folder / "base.safetensors"
            save({"base": original}, path)
            records = {}
            for seed in SEEDS:
                check(force=True)
                records[str(seed)] = one_seed(
                    folder, net, codec, cases, seed, check, base, plan["training"], note["sha256"]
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
