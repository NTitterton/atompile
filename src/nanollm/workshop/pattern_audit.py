"""Replay supervised and two-player torque objectives, independent of GPU arithmetic."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import pattern_fit as run

a, t, fit, values = run.a, run.t, run.fit, run.validation.values


def replay(z, q, idx, raw, anchor, digits, cfg):
    """Bound the temporary nonlocal probability table independently of dataset size."""
    totals = {}
    for k in range(0, len(z), 32):
        rows = slice(k, k + 32)
        ids = idx[rows]
        result = a.reference(z[rows], raw[ids], anchor[ids], q[rows], digits, cfg)
        for name, items in result.items():
            totals.setdefault(name, []).append(items)
    return {name: np.concatenate(items) for name, items in totals.items()}


def compare(note, summary, metrics, duel):
    if set(note) != set(summary) | set(metrics) | {"norms"} or any(
        note[k] != v for k, v in summary.items()
    ):
        raise ValueError("Wrong epoch, order or counts")
    norms = note["norms"]
    if len(norms) != 1 + duel or not all(math.isfinite(k) and k >= 0 for k in norms):
        raise ValueError("Unexpected gradients")
    err = {}
    for name, vals in metrics.items():
        diff = abs(float(vals.mean()) - note[name])
        if not math.isfinite(diff) or diff > 1e-8:
            raise ValueError(f"Changed objective for {name}")
        err[name] = diff
    return max(err.values())


def check_trace(actions, raw, blocked, seed, history, trace, anchor, positions):
    """Each branch must begin from the same logits and the tester must start uniform."""
    n = len(actions)
    cfg = run.enc.settings()
    if (
        set(history) != set(a.ARMS[:3])
        or anchor.shape != (n, 16, 4)
        or positions.shape != (n, 17)
        or (np.diff(positions, axis=1) <= 0).any()
        or (positions < 0).any()
        or (positions >= run.enc.WIDTH).any()
    ):
        raise ValueError("Wrong training run")
    digits = a.digit_table(blocked)
    start = None
    expected = set()
    checked = games = steps = 0
    error = 0.0
    for phase in a.ARMS[:3]:
        pre, duel = phase == "supervised", phase == "league"
        if len(history[phase]) != cfg["supervised_epochs" if pre else "game_epochs"]:
            raise ValueError("Incomplete training")
        for e, note in enumerate(history[phase]):
            batches = a.order(cfg, n, seed, e, pre)
            idx = batches.ravel()
            if not np.array_equal(np.sort(idx), np.arange(n)):
                raise ValueError("Missing or repeated training game")
            key = f"{phase}.epoch{e}"
            expected.add(key)
            scores = values(trace[key], (n, 80 if duel else 64))
            z = scores[:, :64].reshape(n, 16, 4)
            if pre:
                metrics = dict(loss=a.cross_entropy(z, actions[idx]))
            else:
                q = scores[:, 64:72] if duel else np.zeros((n, 8))
                if e == 0:
                    count = cfg["batch"]
                    if duel:
                        if not np.array_equal(start, z[:count]) or q[:count].any():
                            raise ValueError("Branches or initial tester differ")
                    else:
                        start = z[:count].copy()
                metrics = replay(z, q, idx, raw, anchor, digits, cfg)
                if not duel:
                    del metrics["tester_loss"], metrics["tester_kl"]
                games += n
            summary = dict(
                epoch=e + 1,
                updates=len(batches),
                examples=n,
                order=t.a.stamp(batches.tolist()),
                tokens=int((positions[idx, -1] + 1).sum()),
            )
            error = max(error, compare(note, summary, metrics, duel))
            steps += len(batches)
            checked += n
    if set(trace) != expected:
        raise ValueError("Unexpected trace keys")
    return dict(examples=checked, games=games, steps=steps, max_mean_error=error)


def report(folder, data):
    _, batch, plan, actions, raw = data
    n = len(actions)
    blocked = t.excluded()
    item = fit.read(folder / "fit.json")
    path = folder / "base.safetensors"
    prefix = item["prefix"]
    if (
        folder.is_symlink()
        or any(f.is_symlink() for f in folder.iterdir())
        or fit.read(folder / "plan.json") != plan
        or any(item[k] != v for k, v in plan.items())
        or item["base"] != digest(path)
        or item["parameters"] != fit.PARAMETERS
        or prefix["plan"] != plan["prefix_plan"]
        or prefix["torch"] != str(torch.__version__)
        or prefix["cuda"] != torch.version.cuda
        or set(item["seeds"]) != set(map(str, run.SEEDS))
    ):
        raise ValueError("Different training inputs or checkpoint")
    base = fit.fit.reader(path)
    if set(base) != {"base"}:
        raise ValueError("Missing reference or extra predictions")
    base = values(base["base"], (n, 72))
    summary = dict(base=a.describe(base[:, :64].reshape(n, 16, 4), actions, raw, blocked))
    checks = {}
    factors = set()
    for seed in run.SEEDS:
        sub = folder / str(seed)
        seed_record = item["seeds"][str(seed)]
        run.confirm(sub, seed_record, seed, item["training"], prefix["sha256"])
        outputs = fit.fit.reader(sub / "scores.safetensors")
        if set(outputs) != set(a.ARMS):
            raise ValueError("Missing trained scores")
        scores = {k: values(v, (n, 8 if k == "tester" else 64)) for k, v in outputs.items()}
        trace = fit.fit.reader(sub / "trace.safetensors")
        checks[str(seed)] = check_trace(
            actions,
            raw,
            blocked,
            seed,
            seed_record["history"],
            trace,
            scores["supervised"].reshape(n, 16, 4),
            batch.lengths.numpy(),
        )
        for role, z in scores.items():
            factors.add(seed_record["files"][role + ".safetensors"])
            if role == "tester":
                q = np.exp(a.logp(a.attack(z, base[:, 64:])))
                summary[a.label(seed, role)] = dict(
                    frequency=np.bincount(q.argmax(1), minlength=8).tolist(),
                    mean_peak=float(q.max(1).mean()),
                )
            else:
                summary[a.label(seed, role)] = a.describe(
                    z.reshape(n, 16, 4), actions, raw, blocked
                )
        print("checked", seed, checks[str(seed)], flush=True)
    if len(factors) != len(run.SEEDS) * len(a.ARMS):
        raise ValueError("Duplicate training checkpoint")
    return dict(
        version="pattern-fit-1",
        protocol=t.a.PIN,
        ledger=t.sweeps.LEDGER,
        rows=n,
        teacher=plan["teacher"],
        training=plan["training"],
        run=item,
        audit=digest(Path(__file__)),
        checks=checks,
        training_metrics=summary,
    )
