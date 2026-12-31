"""Fit separate GPT-OSS players to eight signed responses per context.

Reuse the projection, frozen prefix and immutable tensor formats. Both players
see the same input. The training bank contains only the historical 88 rows.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from atompile.inspection_training import mark
from nanollm.posttrain import backbone
from nanollm.rival import league

from . import blocks, cache
from . import inspection_fit as prior
from . import shim_fit as fit
from . import sign_game as game
from . import sign_prompts as enc

cpu = game.cpu
p = cpu.p
FIT_BYTES = 34_000_000
RAW_BYTES = 6_000_000
WIDTH = cpu.COLS
FINAL = p.GROUP
ROLES = ("forecast", "inspector")


def source():
    modules = (
        game,
        cpu,
        enc,
        enc.common,
        enc.prefix,
        enc.rules,
        p,
        league,
        blocks,
        cache,
        backbone,
        prior,
        prior.previous,
    )
    return {
        **fit.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def manifest(tokens, ck):
    if p.TOKENS.is_symlink() or digest(p.TOKENS) != tokens:
        raise ValueError("Changed prompt receipt")
    doc = fit.read(p.TOKENS)
    if (
        doc["protocol"] != p.PIN
        or set(doc["groups"]["train"]) != {"0"}
        or set(doc["groups"]["test"]) != {"0", "1"}
    ):
        raise ValueError("Different sign groups")
    cfg = p.settings()
    rows = p.locked(doc["board"])["training"]
    codec, tokenizer = enc.common.encoder(ck)
    receipt = dict(
        protocol=p.PIN,
        inputs=doc["board"],
        prompts=tokens,
        tokenizer=tokenizer,
        revision=codec.revision,
        model="gpt-oss",
        adapter=cfg["adapter"],
        optimizer=cfg["optimizer"],
        examples=p.N,
        contexts=p.TRAIN,
        roles=list(ROLES),
        phases=list(p.STAGES),
        metrics=list(cpu.LOSS),
        parameters_per_player=fit.PARAMETERS,
        source=source(),
    )
    return receipt, doc, rows, codec


class Player(fit.Player):
    def forward(self, hidden, positions):
        if positions.shape != (len(hidden), p.COLS):
            raise ValueError("Eight queries required")
        states = fit.fit.head.suffix(self.layer, self.rotary, hidden, positions)
        # Keep both scores for each binary decision. The full readout starts
        # with A...F. Positions 6 and 7 correspond to the digits 0 and 1.
        return self.score(states)[:, :, 6:8].reshape(len(hidden), 2 * p.COLS).contiguous()


@torch.no_grad()
def final(model, states, check, role=None):
    n = len(states)
    if not n or n % FINAL or (role is not None and role not in ROLES):
        raise ValueError("Expected full scoring batches and a known role")
    pieces = []
    for i in range(0, n, FINAL):
        check()
        z = model(*states.take(slice(i, i + FINAL)))
        pieces.append(z if role else torch.cat((z, z), 1))
    z = torch.cat(pieces)
    if (
        not torch.isfinite(z).all()
        or z.shape != (n, WIDTH if role is None else WIDTH // 2)
        or z.dtype != torch.float32
    ):
        raise ValueError("Invalid GPT-OSS scores")
    return z


def activation(net, codec, rows, doc, check):
    expected = doc["groups"]["train"]["0"]
    (part,) = enc.chunks(codec, expected["tokenizer"], rows, "train")
    i, tokens, plan = part
    if i != 0 or plan != expected:
        raise ValueError("Different context")
    hidden, note = enc.common.extract(net, tokens, plan, check)
    return fit.States(hidden.cuda(), tokens.lengths.cuda()), {"0": note}


def optimize(states, table, models, base, check, seed, phase, cfg, *, anchors=None):
    """Each record carries both raw readouts, baseline, losses and gradients."""
    pre = phase == "supervised"
    if (
        phase not in p.STAGES
        or len(models) != 2
        or (anchors is None) != pre
        or len(states) != p.TRAIN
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

            for opt in opts:
                opt.zero_grad(set_to_none=True)
            # Use exactly the current minibatch, including its expert routing.
            with torch.no_grad():
                original = base(*args)
                neutral = torch.cat((original, original), 1)
                ref = None if pre else tuple(item[idx] for item in anchors)
            z = torch.cat((models[0](*args), models[1](*args)), 1)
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
            note["forecast_loss"],
            note["inspector_loss"],
            "brier",
            note["brier"],
            flush=True,
        )
    return trace, history


def summary(epoch, data):
    order = data["order"]
    return dict(
        epoch=epoch,
        examples=order.numel(),
        steps=len(order),
        order=mark(order.numpy()),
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


def folder(root, seed, phase):
    if seed not in p.SEEDS or phase not in p.STAGES:
        raise ValueError("Unknown player")
    return root / f"{seed}-{phase}"


def score_pair(models, states, check):
    return torch.cat(
        [final(player, states, check, role) for role, player in zip(ROLES, models, strict=True)],
        1,
    )


def load_pair(folder, record, models):
    for role, player in zip(ROLES, models, strict=True):
        prior.restore(folder / (role + ".safetensors"), record["adapters"][role], player)


def complete(home, raw_path, job, seed, phase):
    receipt = home / "receipt.json"
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Invalid phase receipt")
    info = fit.read(receipt)
    if (
        info["seed"] != seed
        or info["phase"] != phase
        or info["job"] != job
        or set(info["adapters"]) != set(ROLES)
    ):
        raise ValueError("Mismatched phase")
    pins = {
        raw_path: info["raw"],
        home / "result.safetensors": info["result"],
        home / "history.safetensors": info["trace"],
    }
    for key in ROLES:
        pins[home / (key + ".safetensors")] = info["adapters"][key]
    if any(file.is_symlink() or digest(file) != pin for file, pin in pins.items()):
        raise ValueError("Damaged phase files")
    return info


def train_phase(root, scores, job, seed, phase, models, states, table, base, check, cfg, anchors):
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
            states, table, models, base, check, seed, phase, cfg, anchors=anchors
        )
        history, readout = split_trace(run)
        trace = prior.write_tensor(home / "history.safetensors", history)
        raw = prior.write_tensor(raw_path, readout)
        keys = {}
        for key, m in zip(ROLES, models, strict=True):
            keys[key] = prior.write_tensor(home / (key + ".safetensors"), m.weights())
        before = score_pair(models, states, check)
        result = prior.write_tensor(home / "result.safetensors", {"pair": before})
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
        if not torch.equal(score_pair(models, states, check), before):
            raise ValueError("Reloaded adapters did not reproduce every score")
        atomic_json(receipt, stage)
    else:
        loaded = complete(home, raw_path, job, seed, phase)
        load_pair(home, loaded, models)
        values = fit.fit.reader(home / "result.safetensors")["pair"]
        if not torch.equal(score_pair(models, states, check).cpu(), values):
            raise ValueError("Existing phase no longer reproduces")
    return complete(home, raw_path, job, seed, phase)


def stages(root, scores, job, seed, net, codec, states, table, base, canonical, check, cfg):
    torch.manual_seed(seed)
    models = Player(net, codec), Player(net, codec)
    results = {}
    anchors = None
    for phase in p.STAGES:
        if phase != "supervised":
            home = folder(root, seed, "supervised")
            load_pair(home, results["supervised"], models)
            if anchors is None:
                frozen = fit.fit.reader(home / "result.safetensors")["pair"]
                anchors = (frozen.cuda(), canonical)
        results[phase] = train_phase(
            root, scores, job, seed, phase, models, states, table, base, check, cfg, anchors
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
            table = game.tensors(cpu.lessons(bank), "cuda")
            torch.manual_seed(p.SEEDS[0])
            base = Player(net, codec)
            canonical = final(base, states, check)
            base_pin = prior.write_tensor(root / "base.safetensors", {"base": canonical})
            job = prior.binding(digest(root / "plan.json"), notes, base_pin)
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
