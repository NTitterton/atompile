"""Group the six individual ratings before supervised or game updates.

One batch entry is still one physical game. Only the scoring layer differs
from Sectors. Grouped prompts and labels have the same canonical order.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.posttrain.encode import save
from nanollm.rival import league

from . import blocks, cache
from . import ranking_prefix as enc
from . import shim_audit as audit
from . import shim_fit as fit

k, p, rank = enc.k, enc.p, enc.rank
seeds = p.seeds
MENUS = "ef1e0df6078103f825e2bdfe67c899c30eabc8f181391ec66589b145aeb17a45"


def source():
    return {**enc.source(), __name__: digest(Path(__file__))}


def combine(z):
    """Six A minus B scores and the eight arithmetic mean digit logits."""
    if z.ndim != 3 or z.shape[1:] != (6, 14) or z.dtype != torch.float32:
        raise ValueError("Expected one 14-token readout for each of six options")
    # Widen the six-term sum, then round the mean once to float32. The
    # portable reader recomputes it from the raw logits on CPU.
    mean = z[:, :, 6:].double().mean(1).float()
    return torch.cat([z[:, :, 0] - z[:, :, 1], mean], dim=1)


class Player(fit.Player):
    def ratings(self, hidden, lengths):
        if hidden.ndim != 4 or hidden.shape[1] != 6 or lengths.shape != hidden.shape[:2]:
            raise ValueError("Expected grouped menu states and lengths")
        raw = super().forward(hidden.flatten(0, 1), lengths.flatten())
        return raw.reshape(len(hidden), 6, 14)

    def forward(self, hidden, lengths):
        return combine(self.ratings(hidden, lengths))


def aligned(rows, order):
    expected = np.array([rank.ordering(obs) for obs in rows.obs])
    if order.dtype.kind not in "iu" or not np.array_equal(order, expected):
        raise ValueError("Wrong label permutation")
    return rows.labels[np.arange(len(order))[:, None], order]


def inputs(rows, view, ck):
    cfg = k.settings()
    if (
        tuple(cfg["seeds"]) != seeds()
        or fit.shims.settings()["fit"]["batch"] != 16
        or rows.pin != k.read(k.a.FIT)["run"]["games"]
    ):
        raise ValueError("Different seeds, games or labels")
    codec, groups, plan = enc.prepare(rows.obs, "train", MENUS, view, ck)
    bits = aligned(rows, groups.order)
    record = dict(
        protocol=k.PIN,
        training=digest(k.a.TRAIN),
        menus=MENUS,
        games=rows.pin,
        ordered_labels=k.q.fingerprint(bits.tolist()),
        source=source(),
        prefix_plan=plan,
    )
    return codec, groups, bits, record


def checkpoint(folder, agent, name):
    file = folder / (name + ".safetensors")
    save(agent.weights(), file)
    agent.use(fit.fit.reader(file))


def confirm(folder, item, seed, training, activations):
    if k.read(folder / "receipt.json") != item or item["ranking"] != source():
        raise ValueError("Incorrect seed receipt")
    audit.validate_files(folder, item, seed, training=training, activations=activations)


def one_seed(root, net, codec, states, bits, seed, check, base, training, activations):
    folder = root / str(seed)
    receipt = folder / "receipt.json"
    if folder.is_symlink() or receipt.is_symlink():
        raise ValueError("Unexpected seed location")
    if receipt.exists():
        result = k.read(receipt)
        confirm(folder, result, seed, training, activations)
        return result
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    designer, tester = Player(net, codec), Player(net, codec)
    history, trace, scores = {}, {}, {}
    anchor = None
    for phase in fit.POLICIES[:3]:
        duel = phase == "league"
        if phase != "supervised":
            designer.use(fit.fit.reader(folder / "supervised.safetensors"))
        history[phase], recorded = fit.optimize(
            designer,
            states,
            bits,
            seed,
            phase,
            check,
            anchor=anchor,
            opponent=tester if duel else None,
            base=base if duel else None,
        )
        trace.update({phase + "." + name: z for name, z in recorded.items()})
        checkpoint(folder, designer, phase)
        logits, _ = fit.score(net, designer, states, check)
        scores[phase] = logits[:, :6].contiguous().cpu()
        if phase == "supervised":
            anchor = logits[:, :6].detach()
    checkpoint(folder, tester, "tester")
    z, _ = fit.score(net, tester, states, check)
    scores["tester"] = z[:, 6:].contiguous().cpu()
    save(trace, folder / "trace.safetensors")
    save(scores, folder / "scores.safetensors")
    files = {
        name + ".safetensors": digest(folder / (name + ".safetensors"))
        for name in (*fit.POLICIES, "trace", "scores")
    }
    result = dict(
        seed=seed,
        training=training,
        activations=activations,
        source=fit.source(),
        ranking=source(),
        history=history,
        files=files,
    )
    atomic_json(receipt, result)
    confirm(folder, result, seed, training, activations)
    return result


def key(info):
    return k.q.fingerprint([chunk["activations"] for chunk in info["chunks"]])


def train(folder, data, saved, ck, *, guard=False, reserve=10):
    codec, groups, bits, plan = data
    if folder.is_symlink() or saved.is_symlink() or folder.resolve() == saved.resolve():
        raise ValueError("Use separate real paths for cache and adapters")
    with league.lock(folder, verify=False), league.lock(saved, verify=True):
        output = folder / "fit.json"
        if output.exists():
            raise FileExistsError("Already fitted, check the completed training")
        cache.budget(folder, reserve, 42_000_000)
        league.ensure(folder / "plan.json", plan, verify=False)
        with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss", ck))
            states, info = enc.states(saved, groups, plan["prefix_plan"], check)
            t = time.monotonic()
            torch.manual_seed(seeds()[0])
            base = Player(net, codec)
            original, _ = fit.score(net, base, states, check)
            path = folder / "base.safetensors"
            save({"base": original}, path)
            records = {}
            for seed in seeds():
                check(force=True)
                records[str(seed)] = one_seed(
                    folder, net, codec, states, bits, seed, check, base, plan["training"], key(info)
                )
            report = dict(
                **plan,
                prefix=info,
                base=digest(path),
                seeds=records,
                parameters=fit.PARAMETERS,
                resources=blocks.stats(),
                seconds=time.monotonic() - t,
            )
        atomic_json(output, report)


def check_run(folder, data):
    _, groups, bits, plan = data
    run = k.read(folder / "fit.json")
    base = folder / "base.safetensors"
    info = run["prefix"]
    if (
        any(run[n] != v for n, v in plan.items())
        or k.read(folder / "plan.json") != plan
        or any(info[n] != v for n, v in enc.expected(plan["prefix_plan"]).items())
        or [x["menus"] for x in info["chunks"]] != [[s.start, s.stop] for s in groups.chunks()]
        or set(run["seeds"]) != set(map(str, seeds()))
        or run["base"] != digest(base)
        or run["parameters"] != fit.PARAMETERS
    ):
        raise ValueError("Different ranking run")
    raw = fit.fit.reader(base)
    if set(raw) != {"base"}:
        raise ValueError("Unexpected frozen outputs")
    original = audit.values(raw["base"], (len(bits), 14))
    summary = {"base": audit.describe(bits, original[:, :6])}
    checks = {}
    for seed in seeds():
        item = run["seeds"][str(seed)]
        sub = folder / str(seed)
        confirm(sub, item, seed, run["training"], key(info))
        logits = fit.fit.reader(sub / "scores.safetensors")
        if set(logits) != set(fit.POLICIES):
            raise ValueError("Missing ranking policies")
        scores = {
            role: audit.values(z, (len(bits), 8 if role == "tester" else 6))
            for role, z in logits.items()
        }
        checks[str(seed)] = audit.check_trace(
            bits,
            seed,
            item["history"],
            fit.fit.reader(sub / "trace.safetensors"),
            scores["supervised"],
            groups.lengths.numpy(),
        )
        for role, z in scores.items():
            if role == "tester":
                q = np.exp(audit.logp(audit.tester(z, original)))
                metrics = dict(
                    frequency=np.bincount(q.argmax(1), minlength=8).tolist(),
                    mean_peak=float(q.max(1).mean()),
                )
            else:
                metrics = audit.describe(bits, z)
            summary[fit.name(seed, role)] = metrics
    u = audit.units(bits)
    return dict(
        run=run,
        checks=checks,
        training_metrics=summary,
        rows=len(bits),
        informative=int((u.min(1) != u.max(1)).sum()),
        oracle=float(u.max(1).mean() / 16),
        uniform=float(u.mean() / 16),
    )


def controls(rows):
    first = rank.game.Rules(rows.obs, rows.labels)
    second = rank.Ordinal(rows.obs, rows.labels)
    saved = k.read(k.a.FIT)
    if rows.pin != saved["run"]["games"] or not np.allclose(
        first.weights, saved["ridge"], rtol=0, atol=1e-10
    ):
        raise ValueError("Different control inputs")
    # Keep the exact published coefficients in both the receipt and the decisions.
    first.weights = np.asarray(saved["ridge"])
    return first, second


def summary(root, rows, ck):
    views = {}
    for view in rank.VIEWS:
        folder = root / view
        with league.lock(folder, verify=True):
            note = check_run(folder, inputs(rows, view, ck))
            league.ensure(folder / "audit.json", note, verify=True)
            views[view] = note
    all_factors = {
        item["files"][role + ".safetensors"]
        for result in views.values()
        for item in result["run"]["seeds"].values()
        for role in fit.POLICIES
    }
    if len(all_factors) != len(views) * len(seeds()) * len(fit.POLICIES):
        raise ValueError("Repeated weights")
    ridge, ordinal = controls(rows)
    return dict(
        version="ranking-fit-v1",
        protocol=k.PIN,
        menus=MENUS,
        source=source(),
        original=digest(k.a.FIT),
        views=views,
        ridge=ridge.weights.tolist(),
        ordinal=ordinal.weights.tolist(),
    )
