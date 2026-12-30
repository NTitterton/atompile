"""Recalculate each launch loss and all training diagnostics from saved scores on CPU."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import launch_fit as run
from . import pattern_audit as checks

a, game, fit, values = run.a, run.game, run.fit, run.validation.values


def difference(chosen, frozen):
    """Match the single float32 subtraction, then switch to double precision."""
    result = np.subtract(chosen, frozen, dtype=np.float32).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite difference")
    return result


def replay(z, q, payoff, anchor, cfg):
    if (
        z.shape != anchor.shape
        or z.shape != (len(q), 48)
        or q.shape != (len(z), 8)
        or payoff.shape != (len(z), 48, 8)
    ):
        raise ValueError("Incorrect action distribution")
    lp = a.logp(z)
    lq = a.logp(q)
    ref = a.logp(anchor)
    rewards = np.einsum("ij,ijk,ik->i", np.exp(lp), payoff, np.exp(lq)) / 8
    kl = (np.exp(lp) * (lp - ref)).sum(1)
    pressure = (np.exp(lq) * (lq + math.log(8))).sum(1)
    return dict(
        loss=-rewards + cfg["designer_kl"] * kl,
        tester_loss=rewards + cfg["tester_kl"] * pressure,
        reward=rewards,
        kl=kl,
        tester_kl=pressure,
    )


def describe(z, targets, payoff):
    if z.shape != (len(targets), 48):
        raise ValueError("Wrong design scores")
    lp = a.logp(z)
    best = lp.argmax(1)
    picked = np.arange(len(best)), best
    return dict(
        matches=int(np.sum(best == targets)),
        mean_nll=-float(lp[np.arange(len(best)), targets].mean()),
        mean_peak=float(np.exp(lp[picked]).mean()),
        argmax_reward=float(payoff[picked].mean() / 8),
        mixed_reward=float((np.exp(lp) * payoff.mean(axis=2)).sum(axis=1).mean() / 8),
        actions=np.bincount(best, minlength=48).tolist(),
    )


def check_trace(actions, raw, seed, history, trace, anchor, positions):
    """Each branch must begin from the same logits and the tester must start uniform."""
    n = len(actions)
    cfg = run.enc.settings()
    if (
        set(history) != set(a.ARMS[:3])
        or anchor.shape != (n, 48)
        or positions.shape != (n, 17)
        or (np.diff(positions, axis=1) <= 0).any()
        or (positions < 0).any()
        or (positions >= run.enc.old.WIDTH).any()
    ):
        raise ValueError("Wrong training run")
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
            scores = values(trace[key], (n, 112 if duel else 96))
            z = difference(scores[:, :48], scores[:, 48:96])
            if pre:
                if e == 0 and z[: cfg["batch"]].any():
                    raise ValueError("Wrong initial designer")
                metrics = dict(loss=-a.logp(z)[np.arange(n), actions[idx]])
            else:
                q = difference(scores[:, 96:104], scores[:, 104:112]) if duel else np.zeros((n, 8))
                if e == 0:
                    count = cfg["batch"]
                    if duel:
                        if not np.array_equal(start, z[:count]) or q[:count].any():
                            raise ValueError("Branches or initial tester differ")
                    else:
                        start = z[:count].copy()
                metrics = replay(z, q, raw[idx], anchor[idx], cfg)
                if not duel:
                    del metrics["tester_loss"], metrics["tester_kl"]
                games += n
            summary = dict(
                epoch=e + 1,
                updates=len(batches),
                examples=n,
                order=game.stamp(batches.tolist()),
                tokens=int((positions[idx, -1] + 1).sum()),
            )
            error = max(error, checks.compare(note, summary, metrics, duel))
            steps += len(batches)
            checked += n
    if set(trace) != expected:
        raise ValueError("Unexpected trace keys")
    return dict(examples=checked, games=games, steps=steps, max_mean_error=error)


def report(folder, data):
    _, batch, plan, actions, raw, ids = data
    n = len(actions)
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
    original = np.take_along_axis(base, ids, axis=1)

    def centered(z):
        return difference(np.take_along_axis(z, ids, axis=1), original)

    summary = dict(base=describe(original, actions, raw))
    by_seed = {}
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
        by_seed[str(seed)] = check_trace(
            actions,
            raw,
            seed,
            seed_record["history"],
            trace,
            centered(scores["supervised"]),
            batch.lengths.numpy(),
        )
        for role, z in scores.items():
            factors.add(seed_record["files"][role + ".safetensors"])
            if role == "tester":
                q = np.exp(a.logp(difference(z, base[:, 64:])))
                summary[a.label(seed, role)] = dict(
                    frequency=np.bincount(q.argmax(1), minlength=8).tolist(),
                    mean_peak=float(q.max(1).mean()),
                )
            else:
                summary[a.label(seed, role)] = describe(centered(z), actions, raw)
        print("checked", seed, by_seed[str(seed)], flush=True)
    if len(factors) != len(run.SEEDS) * len(a.ARMS):
        raise ValueError("Duplicate training checkpoint")
    return dict(
        version="launch-fit-1",
        rules=run.enc.io.PIN,
        tokens=plan["tokens"],
        plan=plan["plan"],
        rows=n,
        teacher=plan["teacher"],
        training=plan["training"],
        run=item,
        audit=digest(Path(__file__)),
        checks_code=digest(Path(checks.__file__)),
        checks=by_seed,
        training_metrics=summary,
    )
