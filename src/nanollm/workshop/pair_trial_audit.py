"""Replay the full 432 by 8 game on CPU, including every training step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import pair_trial_fit as f
from . import pattern_audit as audit

r, g, a, b, fit, N = f.r, f.g, f.a, f.b, f.fit, f.N


def objectives(pay, incumbent, targets, anchor, scores, opponent, prior, cfg):
    """Compute the clipped bonus independently from the simulated trial costs."""
    lp = a.logp(prior + scores)
    if anchor is None:
        return dict(loss=-lp[np.arange(len(lp)), targets])
    kl = (np.exp(lp) * (lp - a.logp(prior + anchor))).sum(1)
    lq = a.logp(np.zeros((len(lp), 8)) if opponent is None else opponent)
    worst = pay.max(2)
    gain = np.maximum(incumbent[:, None] - worst, 0)
    bonus = np.minimum(gain[:, :, None], worst[:, :, None] - pay)
    payoff = (gain[:, :, None] + 0.5 * bonus) / (g.c.DENOM * g.SCALE)
    reward = np.einsum("ij,ijk,ik->i", np.exp(lp), payoff, np.exp(lq))
    terms = dict(loss=-reward + cfg["designer_kl"] * kl, reward=reward, kl=kl)
    if opponent is not None:
        cost = (np.exp(lq) * (lq + np.log(8))).sum(1)
        terms.update(tester_loss=reward + cfg["tester_kl"] * cost, tester_kl=cost)
    return terms


def decoder(probes):
    blocked = b.t.excluded()
    values = []
    for p in probes:
        idx = g.order(p)[1] + g.KNOWN
        values.append((g.guess(p, blocked)[0][idx], g.catalog(p.draft)[idx]))
    return values


def actions(z, options):
    return np.array(
        [g.best(row, pred, words) for row, (pred, words) in zip(z, options, strict=True)]
    )


def stats(ids, prepared):
    cost = prepared.measured[np.arange(len(ids)), ids].max(1)
    initial = prepared.incumbent
    return dict(
        choices=f.labels.stamp(ids),
        taken=int((cost < initial).sum()),
        worse=int((cost > initial).sum()),
        trial=float(cost.mean() / g.c.DENOM),
        peak=float(np.minimum(cost, initial).mean() / g.c.DENOM),
        gain=float(np.maximum(initial - cost, 0).mean() / g.c.DENOM),
        best=int((ids == prepared.targets).sum()),
    )


def residual(scores, base):
    if scores.shape != base.shape or scores.shape[1] not in (8, N):
        raise ValueError("Inconsistent residual shape")
    with np.errstate(over="raise", invalid="raise"):
        return (scores.astype(np.float32) - base.astype(np.float32)).astype(np.float64)


def check_trace(prepared, seed, record, saved, anchor):
    batch, targets, pay, prior = prepared.batch, prepared.targets, prepared.measured, prepared.prior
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
        or anchor.shape != (n, N)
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
            data = audit.values(saved[key], (n, 2 * N + 16 if duel else 2 * N + 8))
            delta = residual(data[:, :N], data[:, N : 2 * N])
            op = residual(data[:, 2 * N + 8 :], data[:, 2 * N : 2 * N + 8]) if duel else None
            if e == 0:
                size = cfg["batch"]
                if pre:
                    if delta[:size].any():
                        raise ValueError("Unexpected initial designer")
                elif duel:
                    if op[:size].any() or not np.array_equal(start, data[:size, : 2 * N + 8]):
                        raise ValueError("Mismatch at fork or biased initial tester")
                else:
                    start = data[:size, : 2 * N + 8].copy()
            metrics = objectives(
                pay[idx],
                prepared.incumbent[idx],
                targets[idx],
                None if pre else anchor[idx],
                delta,
                op,
                prior[idx],
                cfg,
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
    plan, targets, prior = prepared.plan, prepared.targets, prepared.prior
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
    base = audit.values(unmodified["base"], (n, N + 8))
    resolver = decoder(prepared.probes)
    frozen = actions(prior, resolver)
    checks, summary = {}, dict(base=stats(frozen, prepared))
    reference = b.sweep.verify_file(f.labels.TRAIN, plan["training"])["controls"]
    if summary["base"]["choices"] != reference["additive"]["choices"]:
        raise ValueError("Prior differs from its untrained control")
    factors = set()
    for seed in r.SEEDS:
        sub = folder / str(seed)
        receipt = item["seeds"][str(seed)]
        f.confirm(sub, receipt, seed, plan, prefix["sha256"])
        raw = fit.fit.reader(sub / "scores.safetensors")
        if set(raw) != set(a.ARMS):
            raise ValueError("Missing designer or tester")
        scores = {k: audit.values(v, (n, 8 if k == "tester" else N)) for k, v in raw.items()}
        anchor = residual(scores["supervised"], base[:, :N])
        checks[str(seed)] = check_trace(
            prepared, seed, receipt["history"], fit.fit.reader(sub / "trace.safetensors"), anchor
        )
        for role, z in scores.items():
            factors.add(receipt["files"][role + ".safetensors"])
            label = a.label(seed, role)
            if role == "tester":
                prob = np.exp(a.logp(residual(z, base[:, N:])))
                summary[label] = dict(
                    frequency=np.bincount(prob.argmax(1), minlength=8).tolist(),
                    mean_peak=float(prob.max(1).mean()),
                )
            else:
                ids = actions(prior + residual(z, base[:, :N]), resolver)
                info = stats(ids, prepared)
                info["departures"] = int((ids != frozen).sum())
                summary[label] = info
        print("checked", seed, checks[str(seed)], flush=True)
    if len(factors) != len(a.ARMS) * len(r.SEEDS):
        raise ValueError("Duplicate adapter")
    return dict(
        version="pair-trial-fit-1",
        run=item,
        checks=checks,
        training_metrics=summary,
        rows=n,
        audit=digest(Path(__file__)),
        **{k: plan[k] for k in ("protocol", "training", "markers", "feedback")},
    )
