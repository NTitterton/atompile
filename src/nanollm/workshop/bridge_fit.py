"""Train both GPT-OSS policies over a table of pair scores in bounded memory.

A whole optimizer step sees every training group. The differentiable table
stays on the CPU. Its readout derivatives are replayed through the attention
adapters one batch at a time, with no update until all scores match.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league

from . import blocks
from . import bridge_loss as game
from . import bridge_prompts as enc
from . import support_fit as shared

p = game.a
fit = shared.fit
prior = shared.prior
cache = shared.cache
ROLES = p.ROLES
WIDTH = p.WIDTH
FINAL = p.BATCH
storage = shared.storage
load_pair = shared.load_pair
complete = shared.complete


def source():
    modules = (p, game, enc, shared, game.game, p.cpu)
    return {
        **shared.source(),
        **enc.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def manifest(study, tokens, ck):
    cfg = p.settings()
    data, inputs, bank = p.locked(study)
    doc = p.tb.read(p.TOKENS, tokens, p.LIMIT)
    check = fit.shims.settings()
    codec, tokenizer = enc.common.encoder(ck)
    groups = doc["groups"]
    if (
        doc["version"] != "bridge-tokens-1"
        or doc["markers"] != data["markers"]
        or doc["interactions"] != data["interactions"]
        or doc["protocol"] != p.PIN
        or set(groups) != {str(i) for i in range(len(enc.partition()))}
        or any(
            v["tokenizer"] != tokenizer
            or v["revision"] != codec.revision
            or v["source"] != enc.source()
            or v["mode"] != "pairs"
            or v["part"] != int(k)
            for k, v in groups.items()
        )
        or cfg["adapter"] != check["adapter"]
        or any(
            cfg["optimizer"][k] != check["fit"][k]
            for k in (
                "batch",
                "clip",
                "supervised_lr",
                "game_lr",
                "tester_lr",
                "betas",
                "eps",
                "weight_decay",
            )
        )
    ):
        raise ValueError("Unexpected prompts or optimizer")
    receipt = dict(
        protocol=p.PIN,
        inputs=study,
        prompts=tokens,
        interactions=data["interactions"],
        tokenizer=tokenizer,
        revision=codec.revision,
        model="gpt-oss",
        adapter=cfg["adapter"],
        optimizer=cfg["optimizer"],
        examples=len(bank),
        groups=data["groups"],
        active=p.ACTIVE,
        contexts=p.CONTEXTS,
        roles=list(ROLES),
        phases=list(p.STAGES),
        metrics=list(p.LOSS),
        parameters_per_player=fit.PARAMETERS,
        source=source(),
    )
    return receipt, doc, inputs, bank, codec


class Player(fit.Player):
    def forward(self, hidden, positions):
        if positions.shape != (len(hidden), 2):
            raise ValueError("Expected two blank markers")
        hidden = fit.fit.head.suffix(self.layer, self.rotary, hidden, positions)
        z = self.score(hidden)
        if z.shape != (len(hidden), 2, 14):
            raise ValueError("Unexpected final vocabulary")
        return torch.cat((z[:, 0, :2], z[:, 1, 6:10]), dim=1)


def joined(models, args):
    left, right = models
    return torch.cat((left(*args)[:, :2], right(*args)[:, 2:]), dim=1)


def batches(states):
    n = len(states)
    if not n or n % FINAL:
        raise ValueError("Expected full scoring batches")
    return (slice(i, i + FINAL) for i in range(0, n, FINAL))


def read(evaluate, states, check):
    values = []
    for group in batches(states):
        check()
        values.append(evaluate(states.take(group)).detach())
    scores = torch.cat(values).cpu()
    if (
        not torch.isfinite(scores).all()
        or scores.shape != (len(states), p.WIDTH)
        or scores.dtype != torch.float32
    ):
        raise ValueError("Invalid GPT-OSS bridge scores")
    return scores


def final(model, states, check):
    return read(lambda args: model(*args), states, check)


def score_pair(models, states, check):
    return read(lambda args: joined(models, args), states, check)


def activation(net, codec, rows, doc, check):
    groups = doc["groups"]
    n = p.CONTEXTS
    check(force=True)
    states = torch.empty((n, enc.WIDTH, enc.prefix.DEPTH), dtype=torch.bfloat16, device="cuda")
    loc = torch.empty((n, len(enc.AT)), dtype=torch.long, device="cuda")
    pos, notes = 0, {}
    for j, tokens, plan in enc.chunks(codec, groups["0"]["tokenizer"], rows):
        if plan != groups[str(j)] or j != len(notes):
            raise ValueError("Different training prompts")
        hidden, note = enc.common.extract(net, tokens, plan, check)
        end = pos + len(hidden)
        states[pos:end].copy_(hidden)
        loc[pos:end].copy_(tokens.lengths)
        del hidden
        notes[str(j)] = note
        pos = end
    if pos != n or notes.keys() != groups.keys():
        raise ValueError("Missing activation rows")
    return fit.States(states, loc), notes


def accumulate(players, states, observed, derivative, check):
    device = states.x.device
    costs = derivative.to(device)
    reference = observed.to(device)
    if (
        reference.shape != costs.shape
        or reference.shape != (len(states), p.WIDTH)
        or costs.requires_grad
    ):
        raise ValueError("Invalid readout derivatives")
    for group in batches(states):
        check()
        z = joined(players, states.take(group))
        if not torch.equal(z.detach(), reference[group]):
            raise ValueError("Replay changed the model scores before backpropagation")
        z.backward(costs[group])


def stats(e, order, mean, norms):
    return dict(
        epoch=e,
        groups=len(order),
        drawings=order.size,
        order=p.pack(order, "<i4"),
        norms=norms.tolist(),
        **dict(zip(p.LOSS, mean.tolist(), strict=True)),
    )


def optimize(states, bank, models, base, check, seed, phase, cfg, *, anchors=None):
    pre = phase == "supervised"
    if (
        (anchors is None) != pre
        or phase not in p.STAGES
        or seed not in p.SEEDS
        or len(states) != p.CONTEXTS
        or len(models) != 2
    ):
        raise ValueError("Wrong game phase or player set")
    opts = [
        fit.optimizer(m, "supervised" if pre else rate)
        for m, rate in zip(models, ("game", "tester"), strict=True)
    ]
    device_bank = game.tensors(bank)
    series, records, metrics, gradients, norms = [], [], [], [], []
    for e in range(cfg["supervised_epochs" if pre else "game_epochs"]):
        start = time.monotonic()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        grouping = p.order(bank, seed, e, phase)
        raw = score_pair(models, states, check)
        if not e and not torch.equal(raw, base if pre else anchors):
            raise ValueError("Changed starting policy")
        mean, grad = game.step(device_bank, grouping, raw, base, cfg, phase, anchors=anchors)
        accumulate(models, states, raw, grad, check)
        norm = (
            torch.stack(
                [
                    torch.nn.utils.clip_grad_norm_(
                        m.trained(), cfg["clip"], error_if_nonfinite=True
                    )
                    for m in models
                ]
            )
            .detach()
            .float()
            .cpu()
        )
        for opt in opts:
            opt.step()
        records.append(raw)
        gradients.append(grad)
        metrics.append(mean)
        norms.append(norm)
        note = stats(e, grouping, mean, norm)
        series.append(note)
        print(
            seed,
            phase,
            e + 1,
            "losses",
            note["design_loss"],
            note["challenge_loss"],
            "regret",
            note["regret"],
            "seconds",
            time.monotonic() - start,
            flush=True,
        )
    trace = dict(
        metrics=torch.stack(metrics), norms=torch.stack(norms), gradients=torch.stack(gradients)
    )
    return trace, {"scores": torch.stack(records)}, series


def folder(root, seed, phase):
    if seed not in p.SEEDS or phase not in p.STAGES:
        raise ValueError("Unknown player")
    return root / f"{seed}-{phase}"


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
        history, readout, series = optimize(
            states, table, models, base, check, seed, phase, cfg, anchors=anchors
        )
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


def stages(root, scores, job, seed, net, codec, states, table, base, check, cfg):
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
                anchors = frozen
        results[phase] = train_phase(
            root, scores, job, seed, phase, models, states, table, base, check, cfg, anchors
        )
    return results


def train(root, scores, study, tokens, ck, *, reserve, raw_reserve, guard=False):
    plan, doc, features, bank, codec = manifest(study, tokens, ck)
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
            states, notes = activation(net, codec, features, doc, check)
            torch.manual_seed(p.SEEDS[0])
            base = Player(net, codec)
            canonical = final(base, states, check)
            del base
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
                    bank,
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
