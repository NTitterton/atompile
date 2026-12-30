"""Rebuild all objectives and compare the information treatment with Pair Trial.

The original 384-position audit is pinned to the earlier run. This study
checks the actual informed positions and reuses its independent NumPy game.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import feedback_fit as driver
from . import pair_trial_audit as old

a, b, r, f, fit, N = old.a, old.b, old.r, old.f, old.fit, old.N
q = driver.q


def positions(batch):
    pos = batch.lengths.numpy()
    meta = batch.description
    if (
        pos.shape != (meta["rows"], 17)
        or pos.dtype != np.int64
        or (pos < 0).any()
        or (pos >= q.WIDTH).any()
        or (np.diff(pos, axis=1) <= 0).any()
        or meta["width"] != q.WIDTH
        or meta["positions"] != b.a.stamp(pos.tolist())
        or meta["tokens"] != int((pos[:, -1] + 1).sum())
        or not np.array_equal(
            pos - pos[:, 0, None],
            np.broadcast_to(np.asarray(meta["offsets"]) - meta["offsets"][0], pos.shape),
        )
    ):
        raise ValueError("Changed feedback query positions")
    return pos


def check_trace(prepared, seed, history, saved, anchor):
    cfg = r.enc.settings()
    pos = positions(prepared.batch)
    n = len(pos)
    if (
        set(history) != set(a.ARMS[:3])
        or anchor.shape != (n, N)
        or prepared.batch.description != prepared.plan["prefix_plan"]["tokens"]
    ):
        raise ValueError("Incomplete training record")
    examples = games = steps = 0
    worst = 0.0
    expected = set()
    first = None
    for role in a.ARMS[:3]:
        pre = role == "supervised"
        duel = role == "league"
        if len(history[role]) != cfg["supervised_epochs" if pre else "game_epochs"]:
            raise ValueError("Wrong epoch count")
        for epoch, receipt in enumerate(history[role]):
            batches = a.order(cfg, n, seed, epoch, pre)
            order = batches.ravel()
            key = f"{role}.epoch{epoch}"
            if key not in saved or not np.array_equal(np.sort(order), np.arange(n)):
                raise ValueError("Missing scores or changed training order")
            expected.add(key)
            z = old.audit.values(saved[key], (n, 2 * N + (16 if duel else 8)))
            delta = old.residual(z[:, :N], z[:, N : 2 * N])
            test = old.residual(z[:, 2 * N + 8 :], z[:, 2 * N : 2 * N + 8]) if duel else None
            if epoch == 0:
                size = cfg["batch"]
                if pre and delta[:size].any():
                    raise ValueError("Biased initial designer")
                if role == "direct":
                    first = z[:size, : 2 * N + 8].copy()
                if duel and (test[:size].any() or not np.array_equal(first, z[:size, : 2 * N + 8])):
                    raise ValueError("Different starting points for the two branches")
            metrics = old.objectives(
                prepared.measured[order],
                prepared.incumbent[order],
                prepared.targets[order],
                None if pre else anchor[order],
                delta,
                test,
                prepared.prior[order],
                cfg,
            )
            summary = dict(
                epoch=epoch + 1,
                updates=len(batches),
                examples=n,
                order=b.a.stamp(batches.tolist()),
                tokens=int((pos[order, -1] + 1).sum()),
            )
            worst = max(worst, old.audit.compare(receipt, summary, metrics, duel))
            steps += len(batches)
            examples += n
            if not pre:
                games += n
    if expected != set(saved):
        raise ValueError("Unexpected additional training history")
    return dict(examples=examples, games=games, steps=steps, max_mean_error=worst)


def matching(plan):
    reference = b.sweep.verify_file(f.REPORT, q.grid.settings()["prior"]["fit"])
    run = reference["run"]
    if (
        plan["protocol"] != q.grid.PIN
        or plan["original"] != digest(f.REPORT)
        or plan["source"] != driver.source()
        or any(
            plan[k] != run[k]
            for k in (
                "training",
                "study",
                "feedback",
                "measurements",
                "targets",
                "predicted",
                "incumbent",
            )
        )
        or set(run["seeds"]) != set(map(str, r.SEEDS))
        or not plan["prefix_plan"]["informed"]
    ):
        raise ValueError("Unmatched training controls")
    return reference


def report(folder, prepared):
    n = len(prepared.targets)
    plan = prepared.plan
    reference = matching(plan)
    item = fit.read(folder / "fit.json")
    note = item["prefix"]
    path = folder / "base.safetensors"
    if (
        folder.is_symlink()
        or any(p.is_symlink() for p in folder.iterdir())
        or fit.read(folder / "plan.json") != plan
        or any(item[k] != v for k, v in plan.items())
        or item["base"] != digest(path)
        or item["parameters"] != fit.PARAMETERS
        or note["plan"] != plan["prefix_plan"]
        or note["torch"] != str(torch.__version__)
        or note["cuda"] != torch.version.cuda
        or set(item["seeds"]) != set(reference["checks"])
    ):
        raise ValueError("Unmatched training record or base")
    raw = fit.fit.reader(path)
    if set(raw) != {"base"}:
        raise ValueError("Unexpected frozen reference")
    base = old.audit.values(raw["base"], (n, N + 8))
    options = old.decoder(prepared.probes)
    additive = old.actions(prepared.prior, options)
    stats = {"base": old.stats(additive, prepared)}
    if stats["base"] != reference["training_metrics"]["base"]:
        raise ValueError("Different additive control")
    checks = {}
    weights = set()
    for seed in r.SEEDS:
        sub = folder / str(seed)
        rec = item["seeds"][str(seed)]
        f.confirm(sub, rec, seed, plan, note["sha256"])
        values = fit.fit.reader(sub / "scores.safetensors")
        if set(values) != set(a.ARMS):
            raise ValueError("Missing a designer or tester")
        scores = {k: old.audit.values(v, (n, 8 if k == "tester" else N)) for k, v in values.items()}
        anchor = old.residual(scores["supervised"], base[:, :N])
        checks[str(seed)] = check_trace(
            prepared, seed, rec["history"], fit.fit.reader(sub / "trace.safetensors"), anchor
        )
        earlier = reference["checks"][str(seed)]
        if any(checks[str(seed)][k] != earlier[k] for k in ("steps", "examples", "games")):
            raise ValueError("Unequal optimization budgets")
        for role, z in scores.items():
            weights.add(rec["files"][role + ".safetensors"])
            name = a.label(seed, role)
            if role == "tester":
                probs = np.exp(a.logp(old.residual(z, base[:, N:])))
                stats[name] = dict(
                    frequency=np.bincount(probs.argmax(1), minlength=8).tolist(),
                    mean_peak=float(probs.max(1).mean()),
                )
            else:
                choices = old.actions(prepared.prior + old.residual(z, base[:, :N]), options)
                stats[name] = dict(
                    **old.stats(choices, prepared), departures=int((choices != additive).sum())
                )
        print("replayed", seed, checks[str(seed)], flush=True)
    if len(weights) != len(a.ARMS) * len(r.SEEDS):
        raise ValueError("Duplicate adapter")
    return dict(
        version="load-feedback-fit-1",
        run=item,
        checks=checks,
        training_metrics=stats,
        rows=n,
        audit=digest(Path(__file__)),
        objectives=digest(Path(old.__file__)),
        **{k: plan[k] for k in ("protocol", "original", "training", "markers", "feedback")},
    )
