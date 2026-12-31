"""Matched repeat of Neighbor Repairs with within-request centering throughout training.

The update loops stay byte-for-byte aligned with the registered historical training
program. A test checks their sources so the one change in adjusted() remains isolated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from atompile import neighbor_panels as s
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import neighbor_fit as earlier

original = earlier.original
a, fit, game, enc = earlier.a, earlier.fit, earlier.game, earlier.enc
validation = earlier.validation
Player, reload_weights = earlier.Player, earlier.reload_weights
SEEDS, legal, supervise = earlier.SEEDS, earlier.legal, earlier.supervise
Games = earlier.Games
FIT = Path("reports/centered-fit.json")
RULES = Path("configs/three-repairs.json")
PIN = "09e00a5e37113b6284e25eaa30c3c2bc00897fde626db3fbd15efe97a3028320"


def source():
    return {
        **earlier.source(),
        earlier.__name__: digest(Path(earlier.__file__)),
        __name__: digest(Path(__file__)),
    }


def settings():
    if RULES.is_symlink() or digest(RULES) != PIN:
        raise ValueError("Changed repair protocol")
    config = json.loads(RULES.read_bytes())
    old = enc.settings()
    if (
        config["version"] != "three-repairs-1"
        or config["seeds"] != list(SEEDS)
        or config["supervision_epochs"] != old["supervised_epochs"]
        or config["game_epochs"] != old["game_epochs"]
        or config["train"] != game.TRAIN
        or config["correction_limit"] != 0.5
    ):
        raise ValueError("Need the same training schedule as Neighbor Repairs")
    for file, pin in config["sources"].items():
        path = Path(file)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed preregistered source " + file)
    return config


def inputs(pin, ck):
    settings()
    codec, batch, ref, actions, payoff, ids, folds, gain = earlier.inputs(pin, ck)
    prior = fit.read(earlier.FIT)
    if (
        prior["rules"] != s.PIN
        or prior["version"] != "neighbor-fit-1"
        or any(prior["run"][k] != v for k, v in ref.items())
    ):
        raise ValueError("Different game, cache or earlier training inputs")
    data = ref.copy()
    data.update(
        version="centered-training-1",
        source=source(),
        study=PIN,
        earlier=digest(earlier.FIT),
        centering="Subtract mean of 48 legal float32 differences in float64 before tanh",
    )
    return codec, batch, data, actions, payoff, ids, folds, gain


def adjusted(z, prior):
    """Subtract an individual offset per row, with the mean in the gradient path."""
    if (
        z.dtype != torch.float32
        or prior.dtype != torch.long
        or prior.shape != z.shape
        or z.shape != (len(z), game.ACTIONS)
    ):
        raise ValueError("Expected all legal edits")
    x = z.double()
    return prior.double() * (2 / s.model.SCALE) + (x - x.mean(1, keepdim=True)).tanh()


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
