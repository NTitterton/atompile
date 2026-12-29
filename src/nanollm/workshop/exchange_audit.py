"""Verify every training decision and objective by separate scalar enumeration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import exchange_fit as run

a, api, t, enc = run.a, run.api, run.t, run.enc
fit = run.fit
values = run.validation.values
WIDTH = run.WIDTH


def compare(note, expected, metrics, duel):
    if set(note) != set(expected) | set(metrics) | {"norms"} or any(
        note[k] != v for k, v in expected.items()
    ):
        raise ValueError("Wrong epoch or counts")
    norms = note["norms"]
    if len(norms) != (1 + duel) or any(not math.isfinite(k) or k < 0 for k in norms):
        raise ValueError("Bad gradient trace")
    err = 0.0
    for key, amount in metrics.items():
        diff = abs(float(amount) - note[key])
        if not math.isfinite(diff) or diff > 1e-9:
            raise ValueError(f"Wrong objective {key}")
        err = max(err, diff)
    return err


def check_trace(rows, gains, seed, history, trace, anchor, positions):
    n = len(rows)
    cfg = enc.settings()
    if (
        set(history) != set(t.ARMS[:3])
        or anchor.shape != (n, WIDTH)
        or positions.shape != (n, enc.COUNT)
        or (positions < 0).any()
        or (positions >= enc.WIDTH).any()
        or len(gains) != n
    ):
        raise ValueError("Unexpected fitting layout")
    for row, pos in zip(rows, positions, strict=True):
        count = len(row["chains"])
        if (
            np.any(pos[count:-1])
            or pos[0] <= 0
            or pos[count - 1] >= pos[-1]
            or (np.diff(pos[:count]) <= 0).any()
        ):
            raise ValueError("Wrong chain positions")
    active = np.asarray([i for i, m in enumerate(gains) if a.supervised(m)[1]])
    first = None
    steps = seen = played = 0
    expected = set()
    maxerr = 0.0
    for phase in t.ARMS[:3]:
        pre, duel = phase == "supervised", phase == "league"
        use = active if pre else np.arange(n)
        if len(history[phase]) != cfg["supervised_epochs" if pre else "game_epochs"]:
            raise ValueError("Missing epoch")
        for e, note in enumerate(history[phase]):
            batches = a.split(use, seed, e, pre, cfg)
            ix = np.concatenate(batches)
            key = f"{phase}.epoch{e}"
            expected.add(key)
            z = values(trace[key], (len(ix), WIDTH + 16 * duel))
            if not np.array_equal(np.sort(ix), use):
                raise ValueError("Missing game")
            if np.any(z[:, :WIDTH][positions[ix, :WIDTH] == 0]):
                raise ValueError("Nonzero padding")
            if not pre and not e:
                start = z[: len(batches[0])]
                if not duel:
                    first = start
                elif (
                    not np.array_equal(start[:, :WIDTH], first) or start[:, WIDTH : WIDTH + 8].any()
                ):
                    raise ValueError("Different branches or nonuniform initial opponent")
            metrics = []
            for i, j in enumerate(ix):
                q = z[i, WIDTH : WIDTH + 8] if duel else None
                metrics.append(
                    a.metrics(rows[j], gains[j], z[i, :WIDTH], cfg, None if pre else anchor[j], q)
                )
            reference = {k: math.fsum(m[k] for m in metrics) / len(metrics) for k in metrics[0]}
            summary = dict(
                epoch=e + 1,
                updates=len(batches),
                examples=len(ix),
                order=api.fingerprint([v.tolist() for v in batches]),
                tokens=int((positions[ix, -1] + 1).sum()),
            )
            maxerr = max(maxerr, compare(note, summary, reference, duel))
            steps += len(batches)
            seen += len(ix)
            if not pre:
                played += len(ix)
    if set(trace) != expected:
        raise ValueError("Extra optimization trace")
    return dict(
        supervised_population=len(active),
        examples=seen,
        games=played,
        steps=steps,
        max_mean_error=maxerr,
    )


def report(folder, data):
    _, batch, plan, rows, gains = data
    n = len(rows)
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
        raise ValueError("Changed optimization or checkpoint")
    base = fit.fit.reader(path)
    if set(base) != {"base"}:
        raise ValueError("Changed reference")
    base = values(base["base"], (n, WIDTH + 8))
    summary = dict(base=a.describe(rows, gains, base[:, :WIDTH]))
    checks = {}
    factors = set()
    for seed in run.SEEDS:
        sub = folder / str(seed)
        record = item["seeds"][str(seed)]
        run.confirm(sub, record, seed, item["training"], prefix["sha256"])
        output = fit.fit.reader(sub / "scores.safetensors")
        if set(output) != set(t.ARMS):
            raise ValueError("Missing trained policies")
        scores = {k: values(v, (n, 8 if k == "tester" else WIDTH)) for k, v in output.items()}
        trace = fit.fit.reader(sub / "trace.safetensors")
        checks[str(seed)] = check_trace(
            rows, gains, seed, record["history"], trace, scores["supervised"], batch.lengths.numpy()
        )
        for role, z in scores.items():
            factors.add(record["files"][role + ".safetensors"])
            name = f"{role}-{seed}"
            if role == "tester":
                attack = a.test_logits(z, base[:, WIDTH:])
                weights = np.exp(np.stack([a.logsoftmax(v) for v in attack]))
                summary[name] = dict(
                    frequency=np.bincount(weights.argmax(1), minlength=8).tolist(),
                    mean_peak=float(weights.max(1).mean()),
                )
            else:
                summary[name] = a.describe(rows, gains, z)
        print("checked", seed, checks[str(seed)], flush=True)
    if len(factors) != len(run.SEEDS) * len(t.ARMS):
        raise ValueError("Duplicated weights")
    return dict(
        version="exchange-fit-1",
        protocol=api.SPEC,
        inventory=plan["inventory"],
        rows=n,
        training=plan["training"],
        tokens=plan["tokens"],
        run=item,
        audit=digest(Path(__file__)),
        checks=checks,
        training_metrics=summary,
    )
