"""Fit two disjoint GPT-OSS-120B projection adapters on exact inspection payoffs.

Freeze the 35-layer prefix, reconstructing it from the pinned model each run.
Keep only low-rank weights and readout traces. No hidden activations are saved.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import inspection_game as game
from . import inspection_prompts as enc
from . import launch_fit as previous
from . import shim_fit as fit

cpu, dev = game.cpu, enc.dev
p = dev.p
D, T = cpu.D, cpu.T
FIT_BYTES = 151_000_000
RAW_BYTES = 183_000_000
WIDTH = cpu.COLS
FINAL = p.GROUP


def source():
    modules = (game, cpu, dev, enc, p, league, blocks, cache, backbone, previous)
    return {
        **fit.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def manifest(tokens, ck):
    if p.TOKENS.is_symlink() or digest(p.TOKENS) != tokens:
        raise ValueError("Changed prompt receipt")
    doc = fit.read(p.TOKENS)
    if doc["protocol"] != p.PIN or set(doc["groups"]) != {str(i) for i in range(5)}:
        raise ValueError("Different training inputs")
    cfg = p.settings()
    bank = dev.checked(doc["training"])
    codec, tokenizer = enc.common.encoder(ck)
    receipt = dict(
        protocol=p.PIN,
        inputs=doc["training"],
        prompts=tokens,
        tokenizer=tokenizer,
        revision=codec.revision,
        model="gpt-oss",
        adapter=cfg["adapter"],
        optimizer=cfg["optimizer"],
        drafts=p.TRAIN,
        roles=list(cpu.ROLES),
        phases=list(p.PHASES),
        metrics=list(cpu.LOSS),
        parameters_per_player=fit.PARAMETERS,
        source=source(),
    )
    return receipt, doc, bank, codec


class Player(fit.Player):
    def forward(self, hidden, positions):
        if positions.shape != (len(hidden), 16):
            raise ValueError("Sixteen queries required")
        states = fit.fit.head.suffix(self.layer, self.rotary, hidden, positions)
        return self.score(states)[:, :, 6:14].contiguous()


def select(actions, ids, role):
    n = len(actions)
    if (
        role not in cpu.ROLES
        or actions.shape != (n, 16, 8)
        or actions.dtype != torch.float32
        or ids.shape != (n, D)
        or ids.dtype != torch.long
    ):
        raise ValueError("Unexpected player readout")
    if role == "designer":
        return actions[:, :, :4].reshape(n, 64).gather(1, ids)
    return actions.reshape(n, T)


def paired(x, y, ids):
    return torch.cat((select(x, ids, "designer"), select(y, ids, "tester")), 1)


@torch.no_grad()
def final(model, states, ids, check, role=None):
    n = len(states)
    if n % FINAL or ids.shape != (n, D):
        raise ValueError("Canonical scoring uses complete batches")
    pieces = []
    for i in range(0, n, FINAL):
        check()
        sl = slice(i, i + FINAL)
        out = model(*states.take(sl))
        pieces.append(paired(out, out, ids[sl]) if role is None else select(out, ids[sl], role))
    z = torch.cat(pieces)
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite GPT readout")
    return z


def activation(net, codec, bank, doc, check):
    """Allocate one contiguous bank, then fill it one 512-row group at a time."""
    all_hidden = torch.empty(
        (p.TRAIN, enc.WIDTH, enc.prefix.DEPTH), device="cuda", dtype=torch.bfloat16
    )
    positions = torch.empty((p.TRAIN, 16), device="cuda", dtype=torch.long)
    notes = {}
    groups = enc.chunks(codec, doc["groups"]["0"]["tokenizer"], bank.words, bank.observed, "train")
    for i, tokens, plan in groups:
        if plan != doc["groups"][str(i)]:
            raise ValueError("Different prompts, positions or microbatch")
        part, note = enc.common.extract(net, tokens, plan, check)
        sl = p.group(i, True)
        all_hidden[sl].copy_(part)
        positions[sl].copy_(tokens.lengths)
        notes[str(i)] = note
        del part
    if set(notes) != set(doc["groups"]):
        raise ValueError("Incomplete activation bank")
    return fit.States(all_hidden, positions), notes


def optimize(states, table, ids, models, base, check, seed, phase, cfg, *, anchors=None):
    """Each record carries both raw readouts, baseline, losses and gradients."""
    pre = phase == "supervised"
    if (
        phase not in p.PHASES
        or len(models) != 2
        or (anchors is None) != pre
        or len(states) != p.TRAIN
        or ids.shape != (len(states), D)
    ):
        raise ValueError("Wrong schedule")
    opts = [
        fit.optimizer(m, "supervised" if pre else name)
        for m, name in zip(models, ("game", "tester"), strict=True)
    ]
    device = states.x.device
    epochs = cfg["supervised_epochs" if pre else "game_epochs"]
    trace = {}
    history = []
    for e in range(epochs):
        schedule = p.order(seed, e, "teach" if pre else "game")
        records, gradients, metrics, norms = [], [], [], []
        for step, batch in enumerate(schedule):
            check()
            idx = torch.as_tensor(batch, device=device)
            args = states.take(idx)
            cols = ids[idx]
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            # Use exactly the current minibatch, including its expert routing.
            with torch.no_grad():
                original = base(*args)
                neutral = paired(original, original, cols)
                ref = None if pre else tuple(item[idx] for item in anchors)
            z = paired(models[0](*args), models[1](*args), cols)
            if pre and not e and not step and not torch.equal(z, neutral):
                raise ValueError("The initial adapters changed GPT-OSS")
            z.retain_grad()
            row = game.objectives(z, neutral, table.take(idx), cfg, phase, anchors=ref)
            row[:, :2].mean(0).sum().backward()
            magnitudes = [
                torch.nn.utils.clip_grad_norm_(m.trained(), cfg["clip"], error_if_nonfinite=True)
                for m in models
            ]
            for opt in opts:
                opt.step()
            records.append(torch.cat((z.detach(), neutral), 1))
            gradients.append(z.grad.detach())
            metrics.append(row.detach())
            norms.append(torch.stack(magnitudes).detach())
        series = dict(
            order=torch.tensor(schedule, dtype=torch.long),
            raw=torch.cat(records),
            gradients=torch.cat(gradients),
            metrics=torch.cat(metrics),
            norms=torch.stack(norms),
        )
        if not all(torch.isfinite(x).all() for x in series.values()):
            raise ValueError("Nonfinite training record")
        trace.update({f"{e}.{k}": v.cpu() for k, v in series.items()})
        note = summary(e, {k: trace[f"{e}.{k}"] for k in series})
        history.append(note)
        print(
            seed,
            phase,
            e + 1,
            "losses",
            note["designer"],
            note["tester"],
            "utility",
            note["utility"],
            flush=True,
        )
    return trace, history


def summary(epoch, data):
    order = data["order"]
    return dict(
        epoch=epoch,
        examples=order.numel(),
        steps=len(order),
        order=dev.mark(order.numpy()),
        norm=data["norms"].double().mean(0).tolist(),
        **dict(zip(cpu.LOSS, data["metrics"].double().mean(0).tolist(), strict=True)),
    )


def split_trace(trace):
    raw = {k: v for k, v in trace.items() if k.endswith(".raw")}
    history = {k: v for k, v in trace.items() if k not in raw}
    if (
        not raw
        or len(history) != 4 * len(raw)
        or any(v.shape != (p.TRAIN, 2 * WIDTH) or v.dtype != torch.float32 for v in raw.values())
    ):
        raise ValueError("Malformed training trace")
    return history, raw


def write_tensor(path, data):
    """Never replace a tensor from an earlier invocation with different contents."""
    if path.is_symlink() or path.with_suffix(".partial").is_symlink():
        raise ValueError("Unexpected tensor link")
    if not path.exists():
        save(data, path)
    old = fit.fit.reader(path)
    if old.keys() != data.keys() or any(
        v.dtype != old[k].dtype or not torch.equal(v.cpu(), old[k]) for k, v in data.items()
    ):
        raise ValueError("Changed or unreadable tensor " + path.name)
    return digest(path)


def folder(root, seed, phase):
    if seed not in p.SEEDS or phase not in p.PHASES:
        raise ValueError("Unknown player")
    return root / f"{seed}-{phase}"


def restore(path, pin, model):
    if path.is_symlink() or digest(path) != pin:
        raise ValueError("Changed low rank weights")
    previous.reload_weights(model, path)


def score_pair(models, states, ids, check):
    return torch.cat(
        [
            final(player, states, ids, check, role)
            for role, player in zip(cpu.ROLES, models, strict=True)
        ],
        1,
    )


def load_pair(folder, record, models):
    for role, player in zip(cpu.ROLES, models, strict=True):
        restore(folder / (role + ".safetensors"), record["adapters"][role], player)


def binding(plan, activations, canonical):
    return dict(
        plan=plan, activation={k: v["sha256"] for k, v in activations.items()}, neutral=canonical
    )


def complete(home, raw_path, job, seed, phase):
    receipt = home / "receipt.json"
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Invalid phase receipt")
    info = fit.read(receipt)
    if (
        info["seed"] != seed
        or info["phase"] != phase
        or info["job"] != job
        or set(info["adapters"]) != set(cpu.ROLES)
    ):
        raise ValueError("Mismatched phase")
    pins = {
        raw_path: info["raw"],
        home / "result.safetensors": info["result"],
        home / "history.safetensors": info["trace"],
    }
    for key in cpu.ROLES:
        pins[home / (key + ".safetensors")] = info["adapters"][key]
    if any(file.is_symlink() or digest(file) != pin for file, pin in pins.items()):
        raise ValueError("Damaged phase files")
    return info


def train_phase(
    root, scores, job, seed, phase, models, states, table, ids, base, check, cfg, anchors
):
    home = folder(root, seed, phase)
    raw_path = folder(scores, seed, phase).with_suffix(".safetensors")
    if home.is_symlink():
        raise ValueError("Invalid phase directory")
    home.mkdir(exist_ok=True, mode=0o700)
    if any(f.is_symlink() for f in home.iterdir()):
        raise ValueError("Unexpected file link")
    receipt = home / "receipt.json"
    if not receipt.exists():
        start = time.monotonic()
        run, series = optimize(
            states, table, ids, models, base, check, seed, phase, cfg, anchors=anchors
        )
        history, readout = split_trace(run)
        trace = write_tensor(home / "history.safetensors", history)
        raw = write_tensor(raw_path, readout)
        keys = {}
        for key, m in zip(cpu.ROLES, models, strict=True):
            keys[key] = write_tensor(home / (key + ".safetensors"), m.weights())
        before = score_pair(models, states, ids, check)
        result = write_tensor(home / "result.safetensors", {"pair": before})
        stage = dict(
            job=job,
            seed=seed,
            phase=phase,
            adapters=keys,
            trace=trace,
            raw=raw,
            result=result,
            history=series,
            seconds=time.monotonic() - start,
        )
        # Verify each file by loading into its player after zeroing its factors.
        for player in models:
            with torch.no_grad():
                for v in player.trained():
                    v.zero_()
        load_pair(home, stage, models)
        if not torch.equal(score_pair(models, states, ids, check), before):
            raise ValueError("Reloaded adapters did not reproduce every score")
        atomic_json(receipt, stage)
    else:
        loaded = complete(home, raw_path, job, seed, phase)
        load_pair(home, loaded, models)
        values = fit.fit.reader(home / "result.safetensors")["pair"]
        if not torch.equal(score_pair(models, states, ids, check).cpu(), values):
            raise ValueError("Existing phase no longer reproduces")
    return complete(home, raw_path, job, seed, phase)


def stages(root, scores, job, seed, net, codec, states, table, ids, base, canonical, check, cfg):
    torch.manual_seed(seed)
    models = Player(net, codec), Player(net, codec)
    results = {}
    anchors = None
    for phase in p.PHASES:
        if phase != "supervised":
            home = folder(root, seed, "supervised")
            load_pair(home, results["supervised"], models)
            if anchors is None:
                frozen = fit.fit.reader(home / "result.safetensors")["pair"]
                anchors = (frozen.cuda(), canonical)
        results[phase] = train_phase(
            root, scores, job, seed, phase, models, states, table, ids, base, check, cfg, anchors
        )
    return results


def storage(root, scores, reserve, raw_reserve):
    if (
        root.is_symlink()
        or scores.is_symlink()
        or root.resolve() == scores.resolve()
        or root.resolve() in scores.resolve().parents
        or scores.resolve() in root.resolve().parents
    ):
        raise ValueError("Use separate real work directories")
    same = root.stat().st_dev == scores.stat().st_dev
    cache.budget(root, reserve, FIT_BYTES + (RAW_BYTES if same else 0))
    cache.budget(scores, raw_reserve, RAW_BYTES + (FIT_BYTES if same else 0))
    if any(v.is_symlink() for parent in (root, scores) for v in parent.iterdir()):
        raise ValueError("Unexpected link")


def train(root, scores, tokens, ck, *, reserve, raw_reserve, guard=False):
    plan, doc, bank, codec = manifest(tokens, ck)
    start = time.monotonic()
    if root.is_symlink() or scores.is_symlink() or root.resolve() == scores.resolve():
        raise ValueError("Real distinct directories required")
    with league.lock(root, verify=False), league.lock(scores, verify=False):
        storage(root, scores, reserve, raw_reserve)
        result = root / "fit.json"
        if result.exists():
            raise FileExistsError("Training is complete. Use the audit command.")
        league.ensure(root / "plan.json", plan, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            states, notes = activation(net, codec, bank, doc, check)
            table = game.tensors(bank, "cuda")
            ids = torch.as_tensor(previous.columns(bank.words), device="cuda")
            torch.manual_seed(p.SEEDS[0])
            base = Player(net, codec)
            canonical = final(base, states, ids, check)
            base_pin = write_tensor(root / "base.safetensors", {"base": canonical})
            job = binding(digest(root / "plan.json"), notes, base_pin)
            outcome = {}
            for seed in p.SEEDS:
                check(force=True)
                outcome[str(seed)] = stages(
                    root,
                    scores,
                    job,
                    seed,
                    net,
                    codec,
                    states,
                    table,
                    ids,
                    base,
                    canonical,
                    check,
                    plan["optimizer"],
                )
            report = dict(
                job=job,
                parts=notes,
                seeds=outcome,
                resources=blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(result, report)
        print(result.name, digest(result), flush=True)
