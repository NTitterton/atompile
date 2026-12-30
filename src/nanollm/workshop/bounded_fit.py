"""Limit the designer correction while optimizing and auditing the same 996 games."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from atompile import bounded_chains as api
from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import new_wheels as wheels
from . import single_players as original

r, audit = original.r, original.audit
fit, model, cache = r.fit, r.model, r.cache
FIT = Path("reports/bounded-fit.json")
BRANCH = "bounded"


def source():
    return {
        **r.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (api, wheels, audit, original, r)},
        __name__: digest(Path(__file__)),
    }


def reference():
    rules = wheels.config()
    return original.sealed(rules["sources"][str(r.FIT)])


def inputs(ck, root):
    old = reference()
    codec, batch, plan, rows, gains = r.inputs(ck, root, old["tokens"])
    if len(rows) != 996 or any(old["run"][k] != v for k, v in plan.items()):
        raise ValueError("Training changed since Single Chains")
    meta = dict(
        plan, version="bounded-fit-1", protocol=api.RULES, source=source(), original=digest(r.FIT)
    )
    return codec, batch, meta, rows, gains


def adjust(fixed, raw, neutral):
    if (
        raw.shape != neutral.shape
        or raw.shape != (len(fixed), 2)
        or raw.dtype != torch.float32
        or neutral.dtype != torch.float32
        or fixed.dtype != torch.float64
    ):
        raise ValueError("Incompatible endpoint contrasts")
    change = ((raw[:, 0] - raw[:, 1]) - (neutral[:, 0] - neutral[:, 1])).double()
    return fixed + api.AMP * torch.tanh(change / api.SCALE)


class Batch(r.Batch):
    def center(self, raw, neutral, branch):
        if branch != BRANCH:
            raise ValueError("Expected training with bounded corrections")
        return adjust(self.fixed, raw, neutral)[self.inverse].masked_fill(~self.mask, 0)


class Bank(r.Bank):
    def take(self, rows):
        return Batch(**vars(super().take(rows)))

    def project(self, raw, neutral):
        z = adjust(self.fixed, raw, neutral)
        index = torch.tensor(self.index, device=self.device)
        return z[index].masked_fill(index < 0, 0)


def confirm(folder, receipt, seed, plan, activations):
    if receipt["bounded"] != source():
        raise ValueError("Unexpected bounded policy code")
    r.confirm(folder, receipt, seed, BRANCH, plan["training"], activations)


def one_seed(root, net, codec, bank, games, seed, check, base, frozen, plan, activations):
    folder = root / f"{BRANCH}-{seed}"
    if folder.is_symlink():
        raise ValueError("Unexpected seed path")
    folder.mkdir(mode=0o700, exist_ok=True)
    if any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Unexpected seed file")
    receipt = folder / "receipt.json"
    if receipt.exists():
        item = fit.read(receipt)
        confirm(folder, item, seed, plan, activations)
        return item
    torch.manual_seed(seed)
    designer, tester = model.Player(net, codec), model.Player(net, codec)
    history, trace, scores = {}, {}, {}
    anchor = None
    for phase in r.ARMS:
        path = folder / (phase + ".safetensors")
        if phase != "tester":
            if phase != "supervised":
                r.previous.reload_weights(designer, folder / "supervised.safetensors")
            history[phase], extra = r.optimize(
                designer,
                bank,
                games,
                base,
                seed,
                BRANCH,
                phase,
                check,
                anchor=anchor,
                opponent=tester if phase == "league" else None,
            )
            trace.update(extra)
        agent = tester if phase == "tester" else designer
        save(agent.weights(), path)
        r.previous.reload_weights(agent, path)
        scores[phase] = r.score(
            agent, bank, check, "tester" if phase == "tester" else "design"
        ).cpu()
        if phase == "supervised":
            anchor = bank.project(scores[phase].to(bank.device), frozen).detach()
    save(trace, folder / "trace.safetensors")
    save(scores, folder / "scores.safetensors")
    files = {
        name + ".safetensors": digest(folder / (name + ".safetensors"))
        for name in (*r.ARMS, "trace", "scores")
    }
    item = dict(
        seed=seed,
        branch=BRANCH,
        training=plan["training"],
        activations=activations,
        source=fit.source(),
        single=r.source(),
        bounded=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, item)
    confirm(folder, item, seed, plan, activations)
    return item


def train(folder, data, saved, ck, prior, *, reserve):
    codec, batch, plan, rows, gains = data
    if (
        any(x.is_symlink() for x in (folder, saved, prior))
        or len({x.resolve() for x in (folder, saved, prior)}) != 3
    ):
        raise ValueError("Use separate state folders")
    old = reference()["run"]
    with (
        league.lock(folder, verify=False),
        league.lock(saved, verify=True),
        league.lock(prior, verify=True),
    ):
        output = folder / "fit.json"
        if output.exists() or any(x.is_symlink() for x in folder.iterdir()):
            raise FileExistsError("Completed run or link")
        cache.budget(folder, reserve, 180_000_000)
        league.ensure(folder / "plan.json", plan, verify=False)
        states, note = r.enc.read(saved, plan["prefix_plan"])
        baseline = prior / "base.safetensors"
        if note != old["prefix"] or baseline.is_symlink() or digest(baseline) != old["base"]:
            raise ValueError("Unexpected frozen training outputs")
        with r.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=False) as check:
            net = r.blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            bank = Bank.build(states, batch.panel, "cuda")
            games = r.game.pack(rows, gains, "cuda")
            start = time.monotonic()
            torch.manual_seed(api.SEEDS[0])
            base = model.Player(net, codec)
            comparison = model.compare(base, states)
            print("native", comparison, flush=True)
            frozen = {key: r.score(base, bank, check, key) for key in r.READ}
            path = folder / "base.safetensors"
            same = fit.fit.reader(baseline)
            if set(same) != set(frozen) or any(
                not torch.equal(same[k], v.cpu()) for k, v in frozen.items()
            ):
                raise ValueError("Frozen logits differ from the original run")
            if not path.exists():
                wheels.storage.write_once(path, baseline.read_bytes(), False)
            if digest(path) != old["base"]:
                raise ValueError("Different base logits")
            records = {}
            for seed in api.SEEDS:
                check(force=True)
                records[str(seed)] = one_seed(
                    folder,
                    net,
                    codec,
                    bank,
                    games,
                    seed,
                    check,
                    base,
                    frozen["design"],
                    plan,
                    note["sha256"],
                )
            receipt = dict(
                **plan,
                prefix=note,
                base=digest(path),
                seeds={BRANCH: records},
                parameters=fit.PARAMETERS,
                comparison=comparison,
                resources=r.blocks.stats(),
                seconds=time.monotonic() - start,
            )
        atomic_json(output, receipt)


def predictions(panel, outputs, base):
    n = len(panel.labels)
    if set(outputs) != set(r.ARMS) or set(base) != set(r.READ):
        raise ValueError("Missing player scores")
    frozen = audit.values(base["design"], (n, 2))
    neutral = audit.values(base["tester"], (n, 8))
    scores = {
        k: panel.project(api.policy(panel, audit.values(outputs[k], (n, 2)), frozen))
        for k in r.ARMS[:3]
    }
    attack = panel.adversary(audit.values(outputs["tester"], (n, 8)) - neutral)
    return scores, attack


def replay(rows, gains, seed, history, trace, anchor, panel):
    """Independently check all losses, policy bounds, initial state and action padding."""
    check = audit.check_trace(rows, gains, seed, "guided", history, trace, anchor, panel)
    initial = panel.project(panel.fixed())
    cfg = r.enc.e.settings()
    active = np.array([i for i, m in enumerate(gains) if r.a.supervised(m)[1]])
    limit = 0.0
    for role in r.ARMS[:3]:
        pre = role == "supervised"
        use = active if pre else np.arange(len(rows))
        for epoch in range(len(history[role])):
            ids = np.concatenate(r.a.split(use, seed, epoch, pre, cfg))
            recorded = trace[f"{role}.epoch{epoch}"].numpy()[:, : r.WIDTH]
            limit = max(limit, float(np.abs(recorded - initial[ids]).max()))
    if limit > api.AMP + 1e-12:
        raise ValueError("Out-of-bounds training score")
    return dict(check, largest_correction=limit)


def report(folder, data):
    _, batch, plan, rows, gains = data
    old = reference()
    item = fit.read(folder / "fit.json")
    path = folder / "base.safetensors"
    prefix = item["prefix"]
    if (
        folder.is_symlink()
        or any(f.is_symlink() for f in folder.iterdir())
        or fit.read(folder / "plan.json") != plan
        or any(item[k] != v for k, v in plan.items())
        or item["base"] != digest(path)
        or item["base"] != old["run"]["base"]
        or prefix != old["run"]["prefix"]
        or item["parameters"] != fit.PARAMETERS
        or prefix["torch"] != str(torch.__version__)
        or prefix["cuda"] != torch.version.cuda
        or set(item["seeds"]) != {BRANCH}
        or set(item["seeds"][BRANCH]) != set(map(str, api.SEEDS))
    ):
        raise ValueError("Changed training or checkpoint")
    base = fit.fit.reader(path)
    panel = batch.panel
    raw = audit.values(base["design"], (len(panel.labels), 2))
    controls = dict(base=panel.project(raw[:, 0] - raw[:, 1]), prior=panel.project(panel.fixed()))
    stats = {k: r.a.describe(rows, gains, s) for k, s in controls.items()}
    if any(val != old["training_metrics"][k] for k, val in stats.items()):
        raise ValueError("Different base or fixed rule on training games")
    checks = {}
    factors = set()
    for seed in api.SEEDS:
        name = f"{BRANCH}-{seed}"
        sub = folder / name
        rec = item["seeds"][BRANCH][str(seed)]
        confirm(sub, rec, seed, plan, prefix["sha256"])
        scores, attack = predictions(panel, fit.fit.reader(sub / "scores.safetensors"), base)
        trace = fit.fit.reader(sub / "trace.safetensors")
        checks[name] = replay(rows, gains, seed, rec["history"], trace, scores["supervised"], panel)
        ref = old["checks"][f"guided-{seed}"]
        if any(checks[name][k] != ref[k] for k in ref if k != "max_mean_error"):
            raise ValueError("Different number of updates, examples or queries")
        stats[name] = audit.summary(rows, gains, scores, attack)
        factors.update(rec["files"][k + ".safetensors"] for k in r.ARMS)
        print(name, checks[name], flush=True)
    if len(factors) != len(api.SEEDS) * len(r.ARMS):
        raise ValueError("Duplicate trained adapter")
    return dict(
        version="bounded-fit-audit-1",
        protocol=api.RULES,
        inventory=plan["inventory"],
        rows=len(rows),
        training=plan["training"],
        tokens=plan["tokens"],
        run=item,
        audit=digest(Path(__file__)),
        checks=checks,
        training_metrics=stats,
    )
