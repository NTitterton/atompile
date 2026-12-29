"""Choose an entire gear and a signed load by fitting two GPT-OSS policies."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import pattern_payoff as game
from . import pattern_prefix as enc
from . import pattern_teacher as t
from . import shim_audit as validation

a, fit = game.a, enc.fit
SEEDS = a.game.SEEDS
FIT = Path("reports/pattern-fit.json")


def source():
    return {
        **enc.source(),
        **fit.source(),
        **t.a.modules(t, t.teacher, t.c, a, game, validation, league),
        __name__: digest(Path(__file__)),
    }


def combine(z):
    """Select four digits at each tooth and eight at the load marker."""
    if z.ndim != 3 or z.shape[1:] != (17, 14) or z.dtype != torch.float32:
        raise ValueError("Expected 17 queries and 14 vocabulary rows")
    return torch.cat([z[:, :16, 6:10].flatten(1), z[:, 16, 6:]], 1)


class Player(fit.Player):
    def forward(self, hidden, positions):
        if positions.shape != (len(hidden), 17):
            raise ValueError("Expected one query per tooth followed by a load query")
        states = fit.fit.head.suffix(self.layer, self.rotary, hidden, positions)
        return combine(self.score(states))


def inputs(root, pin, ck):
    codec, batch, plan = enc.prepare("train", ck)
    actions, raw = t.rewards(root, pin)
    if len(actions) != len(batch.ids) or raw.shape != (len(actions), 8, 16, 256):
        raise ValueError("Wrong number of training games")
    info = dict(
        protocol=t.a.PIN,
        ledger=t.sweeps.LEDGER,
        training=digest(t.sweeps.f.REPORTS["train"]),
        teacher=pin,
        actions=t.a.stamp(actions.tolist()),
        tiles=hashlib.sha256(memoryview(raw.astype("<i8", copy=False))).hexdigest(),
        source=source(),
        prefix_plan=plan,
    )
    return codec, batch, info, actions, raw


@dataclass(frozen=True)
class Games:
    states: fit.States
    targets: torch.Tensor
    tiles: torch.Tensor
    excluded: torch.Tensor

    def __len__(self):
        return len(self.states)


def optimize(designer, cases, seed, phase, check, *, anchor=None, opponent=None, base=None):
    cfg = enc.settings()
    pre, duel = phase == "supervised", phase == "league"
    if (
        phase not in a.ARMS[:3]
        or (anchor is None) != pre
        or (opponent is not None) != duel
        or (base is not None) != duel
        or (not pre and anchor.shape != (len(cases), 16, 4))
        or cases.targets.shape != (len(cases), 16)
        or cases.tiles.shape != (len(cases), 8, 16, 256)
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
            z = designer(*args)[:, :64].reshape(-1, 16, 4)
            parts = [z.detach().flatten(1)]
            if pre:
                terms = {"loss": game.imitate(z, cases.targets[idx])}
            else:
                if duel:
                    # Subtract the unmodified scores in *this* batch. The order
                    # of inputs can affect low-precision mixture-of-experts outputs.
                    with torch.no_grad():
                        neutral = base(*args)[:, 64:]
                    q = opponent(*args)[:, 64:] - neutral
                    if not e and not step and torch.count_nonzero(q):
                        raise ValueError("Unexpected initial tester")
                    parts.extend([q.detach(), neutral])
                else:
                    q = z.new_zeros(len(z), 8)
                terms = game.objectives(z, cases.tiles[idx], anchor[idx], q, cases.excluded, cfg)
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
            order=t.a.stamp(plan.tolist()),
            tokens=int((cases.states.lengths[:, -1] + 1).sum()),
            norms=torch.stack(gradients).double().mean(0).tolist(),
            **dict(zip(terms, rows.double().mean(0).tolist(), strict=True)),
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
        or record["pattern"] != source()
    ):
        raise ValueError("Unexpected seed files or model code")
    validation.validate_files(folder, record, seed, training=training, activations=activations)


def one_seed(root, net, codec, cases, seed, check, base, training, activations):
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
                base=base if duel else None,
            )
            trace.update(saved)
        agent = tester if phase == "tester" else designer
        save(agent.weights(), path)
        reload_weights(agent, path)
        z, _ = fit.score(net, agent, cases.states, check)
        scores[phase] = (z[:, 64:] if phase == "tester" else z[:, :64]).contiguous().cpu()
        if phase == "supervised":
            anchor = z[:, :64].reshape(-1, 16, 4).detach()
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
        pattern=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, record)
    confirm(folder, record, seed, training, activations)
    return record


def train(folder, data, saved, ck, *, guard=False, reserve=10):
    codec, batch, plan, labels, raw = data
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate real cache and fit folders")
    with league.lock(folder, verify=False), league.lock(saved, verify=True):
        output = folder / "fit.json"
        if output.exists() or any(f.is_symlink() for f in folder.iterdir()):
            raise FileExistsError("Completed run or unexpected link")
        cache.budget(folder, reserve, 46_000_000)
        league.ensure(folder / "plan.json", plan, verify=False)
        hidden, note = enc.read(saved, plan["prefix_plan"])
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            cases = Games(
                fit.States(hidden.cuda(), batch.lengths.cuda()),
                torch.as_tensor(labels, device="cuda"),
                torch.as_tensor(raw, device="cuda"),
                game.exclusions(t.excluded(), "cuda"),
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
