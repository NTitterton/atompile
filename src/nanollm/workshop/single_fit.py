"""Fit endpoint policies on legal pairs. Share only frozen states and reference outputs."""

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

from . import exchange_fit as previous
from . import single_player as model
from . import single_prefix as enc

task = enc.task
api = task.a
a = task.previous
fit, game, cache, blocks = previous.fit, previous.game, previous.cache, previous.blocks
SEEDS = previous.SEEDS
ARMS = previous.t.ARMS
FIT = Path("reports/single-fit.json")
MICRO = 4
WIDTH = task.WIDTH
GROUP = 384
READ = dict(design=(model.END,), tester=(model.WEAK,))


def source():
    return {
        **previous.source(),
        **enc.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (model, previous)},
        __name__: digest(Path(__file__)),
    }


def inputs(ck, root, token_pin):
    codec, rows, batch = enc.checked(ck, "train", token_pin)
    cfg = enc.settings()
    plan = cfg["pins"][str(enc.SPECS)]
    training = cfg["pins"][str(enc.TRAINING)]
    examples = previous.jobs.load(root, "train", training, plan)
    if [r for _, r, _ in examples] != rows:
        raise ValueError("Mismatched training games")
    header = dict(
        version="single-fit-1",
        protocol=task.RULES,
        inventory=plan,
        training=training,
        tokens=token_pin,
        prefix_plan=batch.plan,
        micro=MICRO,
        group=GROUP,
        source=source(),
    )
    return codec, batch, header, rows, [y for _, _, y in examples]


@dataclass
class Bank:
    header: torch.Tensor
    tails: torch.Tensor
    fixed: torch.Tensor
    index: np.ndarray

    @classmethod
    def build(cls, data, panel, device):
        return cls(
            data["header"].to(device),
            data["tails"].to(device),
            torch.from_numpy(panel.fixed()).to(device),
            panel.index,
        )

    @property
    def device(self):
        return self.header.device

    def take(self, rows):
        # Collapse equal descriptors before the model. The inverse map sends the same
        # scores back to every appearance. Padded positions have zero derivative.
        used = self.index[rows]
        mask = used >= 0
        ids, inv = np.unique(used[mask], return_inverse=True)
        if not len(ids) or not np.all(mask.any(1)) or ids.max() >= len(self.tails):
            raise ValueError("Missing endpoint")
        inverse = np.zeros_like(used)
        inverse[mask] = inv
        idx = torch.as_tensor(ids, device=self.device)
        return Batch(
            self.header,
            self.tails[idx],
            self.fixed[idx],
            torch.as_tensor(inverse, device=self.device),
            torch.as_tensor(mask, device=self.device),
        )


@dataclass
class Batch:
    header: torch.Tensor
    tails: torch.Tensor
    fixed: torch.Tensor
    inverse: torch.Tensor
    mask: torch.Tensor

    def center(self, raw, neutral, branch):
        if (
            branch not in task.BRANCHES
            or raw.shape != neutral.shape
            or raw.shape != (len(self.tails), 2)
        ):
            raise ValueError("Bad chain logits")
        diff = ((raw[:, 0] - raw[:, 1]) - (neutral[:, 0] - neutral[:, 1])).double()
        if branch == "guided":
            diff = diff + self.fixed
        return diff[self.inverse].masked_fill(~self.mask, 0)

    def pressure(self, raw, neutral):
        if raw.shape != neutral.shape or raw.shape != (len(self.tails), 8):
            raise ValueError("Bad attack logits")
        z = (raw - neutral).double()[self.inverse]
        return z.masked_fill(~self.mask[..., None], 0).sum(1) / self.mask.sum(1, keepdim=True)


def forward(player, batch, which):
    return player(batch.header, batch.tails, READ[which])


@torch.no_grad()
def score(agent, bank, check, which):
    parts = []
    for tails in bank.tails.split(GROUP):
        check()
        parts.append(agent(bank.header, tails, READ[which]))
    result = torch.cat(parts, 0)
    if result.dtype != torch.float32 or not result.isfinite().all():
        raise ValueError("Nonfinite chain dictionary")
    return result


def project(bank, branch, raw, frozen):
    if (
        branch not in task.BRANCHES
        or raw.shape != frozen.shape
        or raw.shape != (len(bank.tails), 2)
    ):
        raise ValueError("Invalid dictionary")
    delta = ((raw[:, 0] - raw[:, 1]) - (frozen[:, 0] - frozen[:, 1])).double()
    if branch == "guided":
        delta = delta + bank.fixed
    lookup = torch.tensor(bank.index, device=delta.device)
    return delta[lookup].masked_fill(lookup < 0, 0)


def optimize(
    designer, bank, games, base, seed, branch, phase, check, *, anchor=None, opponent=None
):
    cfg = enc.e.settings()
    pre, duel = phase == "supervised", phase == "league"
    if (
        phase not in ARMS[:3]
        or (anchor is None) != pre
        or duel != (opponent is not None)
        or len(bank.index) != len(games)
        or (not pre and anchor.shape != (len(games), WIDTH))
    ):
        raise ValueError("Inconsistent training options")
    players = [designer]
    opts = [fit.optimizer(designer, "supervised" if pre else "game")]
    if duel:
        players.append(opponent)
        opts.append(fit.optimizer(opponent, "tester"))
    use = games.active if pre else np.arange(len(games))
    epochs = cfg["supervised_epochs" if pre else "game_epochs"]
    history, trace = [], {}
    for epoch in range(epochs):
        batches = a.split(use, seed, epoch, pre, cfg)
        record, gradients, metrics = [], [], []
        queries = 0
        for step, batch in enumerate(batches):
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            for k in range(0, len(batch), MICRO):
                check()
                ix = batch[k : k + MICRO]
                idx = torch.as_tensor(ix, device=bank.device)
                inputs = bank.take(ix)
                queries += len(inputs.tails)
                chosen = games.take(idx)
                with torch.no_grad():
                    frozen = forward(base, inputs, "design")
                original = forward(designer, inputs, "design")
                if pre and not epoch and not step and not torch.equal(original, frozen):
                    raise ValueError("Designer did not start from base")
                z = inputs.center(original, frozen, branch)
                parts = [z.detach()]
                if pre:
                    terms = dict(loss=game.teacher(z, chosen))
                else:
                    if duel:
                        with torch.no_grad():
                            neutral = forward(base, inputs, "tester")
                        attack = forward(opponent, inputs, "tester")
                        q = inputs.pressure(attack, neutral)
                        if not epoch and not step and not torch.equal(attack, neutral):
                            raise ValueError("Tester did not start uniformly")
                        parts.append(q.detach())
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
                torch.nn.utils.clip_grad_norm_(
                    player.trained(), cfg["clip"], error_if_nonfinite=True
                )
                for player in players
            ]
            for opt in opts:
                opt.step()
            gradients.append(torch.stack(norms).detach())
        scores = torch.cat(record)
        values = torch.cat(metrics)
        if (
            scores.dtype != torch.float64
            or not scores.isfinite().all()
            or not values.isfinite().all()
        ):
            raise ValueError("Nonfinite optimization trace")
        trace[f"{phase}.epoch{epoch}"] = scores.cpu()
        note = dict(
            epoch=epoch + 1,
            updates=len(batches),
            examples=len(scores),
            order=api.fingerprint([v.tolist() for v in batches]),
            queries=queries,
            norms=torch.stack(gradients).double().mean(0).tolist(),
            **dict(zip(terms, values.double().mean(0).tolist(), strict=True)),
        )
        history.append(note)
        print(branch, seed, phase, note, flush=True)
    return history, trace


def confirm(folder, record, seed, branch, training, activations):
    if (
        folder.is_symlink()
        or any(f.is_symlink() for f in folder.iterdir())
        or fit.read(folder / "receipt.json") != record
        or record["single"] != source()
        or record["branch"] != branch
    ):
        raise ValueError("Unexpected seed files")
    previous.validation.validate_files(
        folder, record, seed, training=training, activations=activations
    )


def one_seed(
    root, net, codec, bank, games, seed, branch, check, base, frozen, training, activations
):
    folder = root / f"{branch}-{seed}"
    if folder.is_symlink():
        raise ValueError("Unexpected seed path")
    folder.mkdir(mode=0o700, exist_ok=True)
    if any(f.is_symlink() for f in folder.iterdir()):
        raise ValueError("Unexpected seed file")
    receipt = folder / "receipt.json"
    if receipt.exists():
        rec = fit.read(receipt)
        confirm(folder, rec, seed, branch, training, activations)
        return rec
    torch.manual_seed(seed)
    designer, tester = model.Player(net, codec), model.Player(net, codec)
    history, trace, scores = {}, {}, {}
    anchor = None
    for phase in ARMS:
        path = folder / (phase + ".safetensors")
        if phase != "tester":
            if phase != "supervised":
                previous.reload_weights(designer, folder / "supervised.safetensors")
            history[phase], extra = optimize(
                designer,
                bank,
                games,
                base,
                seed,
                branch,
                phase,
                check,
                anchor=anchor,
                opponent=tester if phase == "league" else None,
            )
            trace.update(extra)
        agent = tester if phase == "tester" else designer
        save(agent.weights(), path)
        previous.reload_weights(agent, path)
        z = score(agent, bank, check, "tester" if phase == "tester" else "design")
        scores[phase] = z.cpu()
        if phase == "supervised":
            anchor = project(bank, branch, z, frozen).detach()
    save(trace, folder / "trace.safetensors")
    save(scores, folder / "scores.safetensors")
    files = {
        name + ".safetensors": digest(folder / (name + ".safetensors"))
        for name in (*ARMS, "trace", "scores")
    }
    record = dict(
        seed=seed,
        branch=branch,
        training=training,
        activations=activations,
        source=fit.source(),
        single=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, record)
    confirm(folder, record, seed, branch, training, activations)
    return record


def train(folder, data, saved, ck, *, reserve, branches=None):
    codec, batch, plan, rows, gains = data
    branches = branches or task.BRANCHES
    if (
        folder.is_symlink()
        or saved.is_symlink()
        or folder.resolve() == saved.resolve()
        or tuple(branches) != task.BRANCHES[: len(branches)]
    ):
        raise ValueError("Use separate state folders and fixed order")
    with league.lock(folder, verify=False), league.lock(saved, verify=True):
        output = folder / "fit.json"
        if output.exists() or any(f.is_symlink() for f in folder.iterdir()):
            raise FileExistsError("Completed run or link")
        cache.budget(folder, reserve, 340_000_000)
        league.ensure(folder / "plan.json", plan, verify=False)
        states, note = enc.read(saved, plan["prefix_plan"])
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=False) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            bank = Bank.build(states, batch.panel, "cuda")
            games = game.pack(rows, gains, "cuda")
            start = time.monotonic()
            torch.manual_seed(SEEDS[0])
            base = model.Player(net, codec)
            comparison = model.compare(base, states)
            print("native", comparison, flush=True)
            frozen = {key: score(base, bank, check, key) for key in READ}
            path = folder / "base.safetensors"
            if path.is_file():
                old = fit.fit.reader(path)
                if set(old) != set(frozen) or any(
                    not torch.equal(old[k], v.cpu()) for k, v in frozen.items()
                ):
                    raise ValueError("Different base logits")
            else:
                save({k: v.cpu() for k, v in frozen.items()}, path)
            records = {}
            for branch in branches:
                records[branch] = {}
                for seed in SEEDS:
                    check(force=True)
                    records[branch][str(seed)] = one_seed(
                        folder,
                        net,
                        codec,
                        bank,
                        games,
                        seed,
                        branch,
                        check,
                        base,
                        frozen["design"],
                        plan["training"],
                        note["sha256"],
                    )
            report = dict(
                **plan,
                prefix=note,
                base=digest(path),
                seeds=records,
                parameters=fit.PARAMETERS,
                comparison=comparison,
                resources=blocks.stats(),
                seconds=time.monotonic() - start,
            )
        if branches == task.BRANCHES:
            atomic_json(output, report)
