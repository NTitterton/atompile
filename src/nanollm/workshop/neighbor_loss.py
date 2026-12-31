"""Reconstruct the corrected logits, soft targets and simultaneous game on CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest

from . import launch_audit as reference
from . import neighbor_fit as run

checks = reference.checks
a, game, fit, values = run.a, run.game, run.fit, run.validation.values
difference, replay = reference.difference, reference.replay


def corrected(z, prior):
    if (
        z.shape != prior.shape
        or z.shape != (len(z), 48)
        or prior.dtype != np.int64
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid prior or correction")
    return 2.0 * prior / run.s.model.SCALE + np.tanh(z)


def cross_entropy(gain, z):
    if (
        z.shape != gain.shape
        or z.shape != (len(z), 48)
        or gain.dtype != np.int64
        or np.min(gain) < 0
        or np.max(gain) > 128
    ):
        raise ValueError("Unexpected soft labels")
    weight = np.exp(gain - gain.max(1, keepdims=True))
    return -(a.logp(z) * weight).sum(1) / weight.sum(1)


def metrics(z, actions, raw, prior, gain):
    choices = z.argmax(1)
    former = prior.argmax(1)
    picked = np.arange(len(z)), choices
    if np.any(prior.max(1) - prior[picked] > run.s.model.SCALE):
        raise ValueError("The correction overturned a lead greater than one start")
    return dict(
        **reference.describe(z, actions, raw),
        soft_loss=float(cross_entropy(gain, z).mean()),
        retained=int(gain[picked].sum()),
        changes_from_neighbors=int((choices != former).sum()),
    )


def check_trace(gain, prior, raw, seed, history, trace, anchor, positions):
    """Each branch must begin from the same logits and the tester must start uniform."""
    n = len(gain)
    cfg = run.enc.settings()
    if (
        set(history) != set(a.ARMS[:3])
        or gain.shape != (n, 48)
        or prior.shape != gain.shape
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
            shift = difference(scores[:, :48], scores[:, 48:96])
            z = corrected(shift, prior[idx])
            if pre:
                if e == 0 and shift[: cfg["batch"]].any():
                    raise ValueError("Wrong initial designer")
                metrics = dict(loss=cross_entropy(gain[idx], z))
            else:
                q = difference(scores[:, 96:104], scores[:, 104:112]) if duel else np.zeros((n, 8))
                if e == 0:
                    count = cfg["batch"]
                    if duel:
                        if not np.array_equal(start, shift[:count]) or q[:count].any():
                            raise ValueError("Branches or initial tester differ")
                    else:
                        start = shift[:count].copy()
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
    _, batch, plan, actions, raw, ids, prior, gain = data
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
        or plan["rules"] != run.s.PIN
        or plan["prior"] != game.stamp(prior.tolist())
        or plan["teacher"] != game.stamp(gain.tolist())
        or plan["reference_labels"] != game.stamp(actions.tolist())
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
        return corrected(difference(np.take_along_axis(z, ids, axis=1), original), prior)

    summary = dict(
        base=reference.describe(original, actions, raw),
        neighbors=metrics(
            corrected(np.zeros_like(prior, dtype=np.float64), prior), actions, raw, prior, gain
        ),
    )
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
            gain,
            prior,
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
                summary[a.label(seed, role)] = metrics(centered(z), actions, raw, prior, gain)
        print("checked", seed, by_seed[str(seed)], flush=True)
    if len(factors) != len(run.SEEDS) * len(a.ARMS):
        raise ValueError("Duplicate training checkpoint")
    return dict(
        version="neighbor-fit-1",
        rules=run.s.PIN,
        development=plan["development"],
        prior=plan["prior"],
        reference_audit=digest(Path(reference.__file__)),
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
