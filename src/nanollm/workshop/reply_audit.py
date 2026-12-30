"""Recheck every best-reply update on CPU against its earlier uniform-opponent run."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import feedback_audit as prior
from . import reply_fit as model

rule, a, b, r, fit, N = model.rule, prior.a, prior.b, prior.r, prior.fit, model.N
old = prior.old


def trace(data, seed, anchor, history, scores, reference):
    cfg = r.enc.settings()
    n = len(data.probes)
    pos = data.batch.lengths.numpy()
    if (
        n != 1024
        or anchor.shape != (n, N)
        or pos.shape != (n, 17)
        or data.batch.description["positions"] != b.a.stamp(pos.tolist())
        or set(history) != set(rule.ROLES)
    ):
        raise ValueError("Unexpected training inventory")
    expected = set()
    maximum = 0.0
    counts = 0
    updates = 0
    for role in rule.ROLES:
        if len(history[role]) != cfg["game_epochs"]:
            raise ValueError("Unexpected epoch count")
        for e, record in enumerate(history[role]):
            batches = a.order(cfg, n, seed, e, False)
            order = batches.ravel()
            key = f"{role}.epoch{e}"
            expected.add(key)
            if key not in scores or not np.array_equal(np.sort(order), np.arange(n)):
                raise ValueError("Missing game or changed permutation")
            x = old.audit.values(scores[key], (n, 2 * N + 8))
            ref = old.audit.values(reference[f"direct.epoch{e}"], x.shape)
            if (
                not np.array_equal(x[:, N:], ref[:, N:])
                or e == 0
                and not np.array_equal(x[: cfg["batch"]], ref[: cfg["batch"]])
            ):
                raise ValueError("Different base values, initialization or order")
            z = data.prior[order] + old.residual(x[:, :N], x[:, N : 2 * N])
            metrics = rule.evaluate(
                data.measured[order], data.incumbent[order], z, (data.prior + anchor)[order], role
            )
            summary = dict(
                epoch=e + 1,
                updates=len(batches),
                examples=n,
                order=b.a.stamp(batches.tolist()),
                tokens=int((pos[order, -1] + 1).sum()),
            )
            maximum = max(maximum, old.audit.compare(record, summary, metrics, False))
            counts += n
            updates += len(batches)
    if expected != set(scores):
        raise ValueError("Unexpected training trace")
    return dict(updates=updates, examples=counts, max_mean_error=maximum)


def audit(mode, folder, originals, prepared):
    data, run = prepared
    plan = model.experiment(mode, run)
    item = fit.read(folder / "fit.json")
    if (
        folder.is_symlink()
        or any(p.is_symlink() for p in folder.iterdir())
        or {p.name for p in folder.iterdir()} != {"fit.json", "plan.json", *map(str, rule.SEEDS)}
        or any(item[k] != v for k, v in plan.items())
        or fit.read(folder / "plan.json") != plan
        or item["parameters"] != fit.PARAMETERS
        or set(item["seeds"]) != set(map(str, rule.SEEDS))
    ):
        raise ValueError("Different training setup or branch set")
    n = len(data.targets)
    baseline = old.audit.values(model.baseline(originals, run), (n, N + 8))[:, :N]
    options = old.decoder(data.probes)
    additive = old.actions(data.prior, options)
    parent = b.sweep.verify_file(model.FITS[mode], plan["reference"])["training_metrics"]
    if old.stats(additive, data) != parent["base"]:
        raise ValueError("Earlier additive result changed")
    checks, observed = {}, {}
    for seed in rule.SEEDS:
        prefix = str(seed)
        home = folder / prefix
        rec = item["seeds"][prefix]
        model.verify_seed(home, rec, seed, plan)
        _, supervised = model.prepared_weights(originals, data, run, seed)
        start = old.residual(old.audit.values(supervised, (n, N)), baseline)
        original = fit.fit.reader(originals / prefix / "trace.safetensors")
        checks[prefix] = trace(
            data, seed, start, rec["history"], fit.fit.reader(home / "trace.safetensors"), original
        )
        raw = fit.fit.reader(home / "scores.safetensors")
        if set(raw) != set(rule.ROLES):
            raise ValueError("Unexpected policy set")
        observed[prefix] = {
            role: parent[a.label(seed, role)] for role in ("supervised", "direct", "league")
        }
        for role, value in raw.items():
            delta = old.residual(old.audit.values(value, (n, N)), baseline)
            picks = old.actions(data.prior + delta, options)
            observed[prefix][role] = dict(
                **old.stats(picks, data), departures=int((picks != additive).sum())
            )
        print(mode, seed, checks[prefix], flush=True)
    return dict(run=item, checks=checks, training_metrics=observed)


def report(root, labels, ck):
    outputs = {}
    for mode in rule.MODES:
        prepared = model.prepare(mode, labels, ck)
        folder = root / "best-reply" / mode
        parent = root / (model.PARENTS[mode] + "-models")
        with r.league.lock(folder, verify=True), r.league.lock(parent, verify=True):
            outputs[mode] = audit(mode, folder, parent, prepared)
    weights = [
        entry["files"][role + ".safetensors"]
        for row in outputs.values()
        for entry in row["run"]["seeds"].values()
        for role in rule.ROLES
    ]
    checks = [c for row in outputs.values() for c in row["checks"].values()]
    if len(set(weights)) != 12 or sum(c["updates"] for c in checks) != 4608:
        raise ValueError("Duplicated designer or wrong training budget")
    return dict(
        version="reply-fit-1",
        protocol=model.SPEC,
        audit=digest(Path(__file__)),
        parents=digest(Path(prior.__file__)),
        objectives=digest(Path(rule.__file__)),
        modes=outputs,
    )
