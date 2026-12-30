"""Replay all 49-way categorical objectives from raw float scores, on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import one_tooth_fit as f
from . import pattern_audit as audit

r, g, a, b, fit = f.r, f.g, f.a, f.b, f.fit


def residual(scores, base):
    if scores.shape != base.shape or scores.shape[1] not in (8, 64):
        raise ValueError("Inconsistent residual shape")
    with np.errstate(over="raise", invalid="raise"):
        return (scores.astype(np.float32) - base.astype(np.float32)).astype(np.float64)


def check_trace(prepared, seed, record, saved, anchor):
    _, batch, _, targets, pay, prior = prepared
    n = len(targets)
    cfg = r.enc.settings()
    expected = set()
    examples = games = steps = 0
    error = 0.0
    positions = batch.lengths.numpy()
    if (
        set(record) != set(a.ARMS[:3])
        or positions.shape != (n, 17)
        or (np.diff(positions, axis=1) <= 0).any()
        or (positions < 0).any()
        or (positions >= r.enc.WIDTH).any()
        or anchor.shape != (n, 64)
    ):
        raise ValueError("Invalid training transcript")
    start = None
    for name in a.ARMS[:3]:
        pre = name == "supervised"
        duel = name == "league"
        epochs = cfg["supervised_epochs" if pre else "game_epochs"]
        if len(record[name]) != epochs:
            raise ValueError("Incomplete run")
        for e, note in enumerate(record[name]):
            schedule = a.order(cfg, n, seed, e, pre)
            idx = schedule.ravel()
            key = f"{name}.epoch{e}"
            expected.add(key)
            if key not in saved or not np.array_equal(np.sort(idx), np.arange(n)):
                raise ValueError("Missing or repeated examples")
            data = audit.values(saved[key], (n, 144 if duel else 136))
            delta = residual(data[:, :64], data[:, 64:128])
            op = residual(data[:, 136:], data[:, 128:136]) if duel else None
            if e == 0:
                size = cfg["batch"]
                if pre:
                    if delta[:size].any():
                        raise ValueError("Unexpected initial designer")
                elif duel:
                    if op[:size].any() or not np.array_equal(start, data[:size, :136]):
                        raise ValueError("Mismatch at fork or biased initial tester")
                else:
                    start = data[:size, :136].copy()
            metrics = g.loss_terms(
                pay[idx], targets[idx], None if pre else anchor[idx], delta, op, prior[idx], cfg
            )
            summary = dict(
                epoch=e + 1,
                updates=len(schedule),
                examples=n,
                order=b.a.stamp(schedule.tolist()),
                tokens=int((positions[idx, -1] + 1).sum()),
            )
            error = max(error, audit.compare(note, summary, metrics, duel))
            examples += n
            games += n * int(not pre)
            steps += len(schedule)
    if set(saved) != expected:
        raise ValueError("Unexpected extra scores")
    return dict(examples=examples, games=games, steps=steps, max_mean_error=error)


def report(folder, prepared):
    _, _, plan, targets, pay, prior = prepared
    n = len(targets)
    path = folder / "base.safetensors"
    item = fit.read(folder / "fit.json")
    prefix = item["prefix"]
    if (
        folder.is_symlink()
        or any(k.is_symlink() for k in folder.iterdir())
        or fit.read(folder / "plan.json") != plan
        or any(item[k] != v for k, v in plan.items())
        or item["base"] != digest(path)
        or item["parameters"] != fit.PARAMETERS
        or prefix["plan"] != plan["prefix_plan"]
        or prefix["torch"] != str(torch.__version__)
        or prefix["cuda"] != torch.version.cuda
        or set(item["seeds"]) != set(map(str, r.SEEDS))
    ):
        raise ValueError("Wrong training inputs or checkpoints")
    unmodified = fit.fit.reader(path)
    if set(unmodified) != {"base"}:
        raise ValueError("Incomplete reference")
    base = audit.values(unmodified["base"], (n, 72))
    checks, summary = {}, dict(base=g.summary(prior.argmax(1), pay, 1))
    reference = b.sweep.verify_file(f.labels.TRAIN, plan["training"])["controls"]
    if summary["base"] != reference[{"plain": "keep", "guided": "additive"}[plan["mode"]]]:
        raise ValueError("Prior differs from its untrained control")
    factors = set()
    for seed in r.SEEDS:
        sub = folder / str(seed)
        receipt = item["seeds"][str(seed)]
        f.confirm(sub, receipt, seed, plan, prefix["sha256"])
        raw = fit.fit.reader(sub / "scores.safetensors")
        if set(raw) != set(a.ARMS):
            raise ValueError("Missing designer or tester")
        scores = {k: audit.values(v, (n, 8 if k == "tester" else 64)) for k, v in raw.items()}
        anchor = residual(scores["supervised"], base[:, :64])
        checks[str(seed)] = check_trace(
            prepared, seed, receipt["history"], fit.fit.reader(sub / "trace.safetensors"), anchor
        )
        for role, z in scores.items():
            factors.add(receipt["files"][role + ".safetensors"])
            label = a.label(seed, role)
            if role == "tester":
                prob = np.exp(a.logp(residual(z, base[:, 64:])))
                summary[label] = dict(
                    frequency=np.bincount(prob.argmax(1), minlength=8).tolist(),
                    mean_peak=float(prob.max(1).mean()),
                )
            else:
                actions = g.logits(residual(z, base[:, :64]), prior).argmax(1)
                info = g.summary(actions, pay, 1)
                info["departures"] = int((actions != prior.argmax(1)).sum())
                summary[label] = info
        print("checked", seed, checks[str(seed)], flush=True)
    if len(factors) != len(a.ARMS) * len(r.SEEDS):
        raise ValueError("Duplicate adapter")
    return dict(
        version="one-tooth-fit-1",
        run=item,
        checks=checks,
        training_metrics=summary,
        rows=n,
        audit=digest(Path(__file__)),
        **{k: plan[k] for k in ("protocol", "training", "order", "mode", "markers", "feedback")},
    )
