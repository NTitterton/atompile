"""Recompute each recorded objective and every saved endpoint decision on CPU."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import exchange_audit as original
from . import single_fit as run

task, fit, api, a = run.task, run.fit, run.api, run.a
WIDTH = task.WIDTH


def values(raw, shape, *, training=False):
    x = raw.numpy()
    if (
        x.shape != shape
        or x.dtype != (np.float64 if training else np.float32)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite scores of the recorded precision and shape")
    return x


def allocations(order, panel):
    total = 0
    for batch in order:
        for i in range(0, len(batch), run.MICRO):
            used = panel.index[batch[i : i + run.MICRO]]
            total += len(np.unique(used[used >= 0]))
    return total


def check_trace(rows, gains, seed, branch, history, trace, anchor, panel):
    n = len(rows)
    cfg = run.enc.e.settings()
    if (
        set(history) != set(run.ARMS[:3])
        or anchor.shape != (n, WIDTH)
        or panel.index.shape != (n, WIDTH)
        or len(gains) != n
        or branch not in task.BRANCHES
    ):
        raise ValueError("Unexpected optimizer layout")
    active = np.asarray([i for i, m in enumerate(gains) if a.supervised(m)[1]])
    first = None
    steps = seen = played = queries = 0
    expected = set()
    maxerr = 0.0
    initial = panel.project(panel.fixed()) if branch == "guided" else np.zeros_like(anchor)
    for phase in run.ARMS[:3]:
        pre, duel = phase == "supervised", phase == "league"
        use = active if pre else np.arange(n)
        if len(history[phase]) != cfg["supervised_epochs" if pre else "game_epochs"]:
            raise ValueError("Missing epoch")
        for epoch, note in enumerate(history[phase]):
            order = a.split(use, seed, epoch, pre, cfg)
            idx = np.concatenate(order)
            key = f"{phase}.epoch{epoch}"
            expected.add(key)
            z = values(trace[key], (len(idx), WIDTH + 8 * duel), training=True)
            if not np.array_equal(np.sort(idx), use) or np.any(z[:, :WIDTH][panel.index[idx] < 0]):
                raise ValueError("Missing game or populated padding")
            if not epoch:
                start = z[: len(order[0])]
                if pre:
                    if not np.array_equal(start, initial[order[0]]):
                        raise ValueError("Wrong initial designer")
                elif not duel:
                    first = start
                elif not np.array_equal(start[:, :WIDTH], first) or start[:, WIDTH:].any():
                    raise ValueError("Inconsistent branch point or challenger")
            scores = []
            for i, j in enumerate(idx):
                attack = z[i, WIDTH:] if duel else None
                scores.append(
                    a.metrics(
                        rows[j], gains[j], z[i, :WIDTH], cfg, None if pre else anchor[j], attack
                    )
                )
            metrics = {k: math.fsum(v[k] for v in scores) / len(scores) for k in scores[0]}
            summary = dict(
                epoch=epoch + 1,
                updates=len(order),
                examples=len(idx),
                order=api.fingerprint([b.tolist() for b in order]),
                queries=allocations(order, panel),
            )
            maxerr = max(maxerr, original.compare(note, summary, metrics, duel))
            steps += len(order)
            seen += len(idx)
            queries += summary["queries"]
            if not pre:
                played += len(idx)
    if set(trace) != expected:
        raise ValueError("Extra training trace")
    return dict(
        supervised_population=len(active),
        examples=seen,
        games=played,
        steps=steps,
        queries=queries,
        max_mean_error=maxerr,
    )


def predictions(panel, branch, output, base):
    n = len(panel.labels)
    if set(output) != set(run.ARMS) or set(base) != set(run.READ):
        raise ValueError("Missing designer or tester")
    frozen = values(base["design"], (n, 2))
    initial = values(base["tester"], (n, 8))
    decisions = {
        k: panel.project(task.policy(panel, branch, values(output[k], (n, 2)), frozen))
        for k in run.ARMS[:3]
    }
    attack = panel.adversary(values(output["tester"], (n, 8)) - initial)
    return decisions, attack


def summary(rows, gains, scores, attack):
    stats = {key: a.describe(rows, gains, v) for key, v in scores.items()}
    weights = np.exp(np.stack([a.logsoftmax(v) for v in attack]))
    stats["tester"] = dict(
        frequency=np.bincount(weights.argmax(1), minlength=8).tolist(),
        mean_peak=float(weights.max(1).mean()),
    )
    return stats


def report(folder, data):
    _, batch, plan, rows, gains = data
    training = plan["training"]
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
        or set(item["seeds"]) != set(task.BRANCHES)
    ):
        raise ValueError("Different training or checkpoint")
    base = fit.fit.reader(path)
    panel = batch.panel
    raw = values(base["design"], (len(panel.labels), 2))
    controls = dict(base=panel.project(raw[:, 0] - raw[:, 1]), prior=panel.project(panel.fixed()))
    stats = {k: a.describe(rows, gains, z) for k, z in controls.items()}
    checks = {}
    factors = set()
    for branch in task.BRANCHES:
        if set(item["seeds"][branch]) != set(map(str, run.SEEDS)):
            raise ValueError("Incomplete seed table")
        for seed in run.SEEDS:
            name = f"{branch}-{seed}"
            sub = folder / name
            rec = item["seeds"][branch][str(seed)]
            run.confirm(sub, rec, seed, branch, training, prefix["sha256"])
            scores, attack = predictions(
                panel, branch, fit.fit.reader(sub / "scores.safetensors"), base
            )
            trace = fit.fit.reader(sub / "trace.safetensors")
            checks[name] = check_trace(
                rows, gains, seed, branch, rec["history"], trace, scores["supervised"], panel
            )
            stats[name] = summary(rows, gains, scores, attack)
            factors.update(rec["files"][k + ".safetensors"] for k in run.ARMS)
            print(name, checks[name], flush=True)
    if len(factors) != len(task.BRANCHES) * len(run.SEEDS) * len(run.ARMS):
        raise ValueError("A trained adapter was duplicated")
    return dict(
        version="single-fit-audit-1",
        protocol=task.RULES,
        inventory=plan["inventory"],
        rows=len(rows),
        training=training,
        tokens=plan["tokens"],
        run=item,
        audit=digest(Path(__file__)),
        checks=checks,
        training_metrics=stats,
    )
