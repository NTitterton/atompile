"""Supervised and simultaneous games for edits preserving all working starts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import protected_starts as p
from atompile.fetch import digest

from . import centered_loss as audit

run = audit.run
fit, a, values, game = audit.fit, audit.a, audit.values, p.g
corrected, difference = audit.corrected, audit.difference
DEV_PIN = "a39ba9c3b0f1177dec097354dcb0cacaa860dab8acd0d61edb1d1aa24336e714"
FIT = p.FIT


def contract(plan):
    # These hashes identify the game, distinct from the immutable prompt cache.
    return game.stamp(
        {
            key: plan[key]
            for key in (
                "study",
                "earlier",
                "development",
                "reference_training",
                "prior",
                "score",
                "teacher",
                "tokens",
                "columns",
            )
        }
    )


def arrays(doc, data):
    raw = np.asarray(data["reward"])
    prior = np.asarray(data["scores"]["prior"])
    gain = np.asarray(data["teacher"])
    if (
        doc["study"] != p.PIN
        or doc["payload"] != game.stamp(data)
        or gain.shape != (p.TRAIN, game.ACTIONS)
        or prior.shape != gain.shape
        or raw.shape != (*gain.shape, 8)
        or any(x.dtype != np.int64 for x in (raw, prior, gain))
        or not np.isin(raw, [-4, 0, 8]).all()
        or not np.isin(gain, [0, 2, 6]).all()
        or ((raw == 8) != (gain[:, :, None] == 6)).any()
        or np.any((gain == 2) & ((raw < 0).sum(2) != 1))
        or int((gain == 6).sum()) != doc["wins"]
        or int((gain == 2).sum()) != doc["single_loss"]
        or (np.abs(prior.astype(float)) > 1024 * p.SCALE).any()
        or not np.array_equal(prior.argmax(1), data["actions"]["prior"])
    ):
        raise ValueError("Changed legal label, reward or excluded-fold prior")
    return raw, prior, gain


def inputs(pin, ck):
    cfg = p.settings()
    if pin != cfg["sources"][str(run.enc.TOKENS)]:
        raise ValueError("Need the same launch prompts")
    codec, batch, ref, actions, _, ids, _, _ = run.inputs(pin, ck)
    previous = fit.read(run.FIT)
    if previous["study"] != run.PIN or any(previous["run"][k] != v for k, v in ref.items()):
        raise ValueError("Unexpected training inputs or reference model")
    doc, data = p.audit(DEV_PIN)
    raw, prior, gain = arrays(doc, data)
    if doc["training"] != ref["training"]:
        raise ValueError("Need the original neighborhoods")
    plan = dict(ref)
    plan.update(
        version="protected-training-run-1",
        source={
            **run.source(),
            __name__: digest(Path(__file__)),
            p.__name__: digest(Path(p.__file__)),
        },
        rules=p.PIN,
        study=p.PIN,
        earlier=digest(run.FIT),
        development=DEV_PIN,
        reference_training=ref["training"],
        prior=game.stamp(prior.tolist()),
        teacher=game.stamp(gain.tolist()),
        score=game.stamp(raw.tolist()),
    )
    plan["training"] = contract(plan)
    return codec, batch, plan, actions, raw, ids, prior, gain


def matched(item, baseline):
    """The target, payoff and initial estimate change. Observations and order do not."""
    if item["reference_training"] != baseline["training"] or item["training"] != contract(item):
        raise ValueError("Wrong reference game or protected training digest")
    for k in ("prior", "teacher", "score"):
        if item[k] == baseline[k]:
            raise ValueError("A former signal was retained")
    for k in ("reference_labels", "tokens", "columns", "plan", "archive", "prefix_plan", "base"):
        if item[k] != baseline[k]:
            raise ValueError("Changed " + k)
    if item["prefix"]["sha256"] != baseline["prefix"]["sha256"]:
        raise ValueError("Different frozen prompt activations")
    for seed in map(str, run.SEEDS):
        for arm in a.ARMS[:3]:
            lhs = item["seeds"][seed]["history"][arm]
            rhs = baseline["seeds"][seed]["history"][arm]
            for x, y in zip(lhs, rhs, strict=True):
                if any(x[k] != y[k] for k in ("epoch", "updates", "examples", "order", "tokens")):
                    raise ValueError("Different training order")


def metrics(z, raw, prior, gain):
    chosen = z.argmax(1)
    idx = np.arange(len(z)), chosen
    if (prior.max(1) - prior[idx] > p.SCALE).any():
        raise ValueError("Exceeded the bounded correction")
    q = raw[idx]
    return dict(
        soft_loss=float(audit.cross_entropy(gain, z).mean()),
        wins=int((gain[idx] == 6).sum()),
        single_loss=int((gain[idx] == 2).sum()),
        mean_reward_uniform=float(q.mean() / 8),
        worst_challenge=float(q.min(1).mean() / 8),
        changed=int((chosen != prior.argmax(1)).sum()),
    )


def report(folder, data):
    _, batch, plan, actions, raw, ids, prior, gain = data
    n = len(actions)
    item = fit.read(folder / "fit.json")
    path = folder / "base.safetensors"
    prefix = item["prefix"]
    previous_run = fit.read(run.FIT)
    matched(item, previous_run["run"])
    if (
        folder.is_symlink()
        or any(f.is_symlink() for f in folder.iterdir())
        or fit.read(folder / "plan.json") != plan
        or any(item[k] != v for k, v in plan.items())
        or item["base"] != digest(path)
        or item["parameters"] != fit.PARAMETERS
        or plan["rules"] != p.PIN
        or plan["study"] != p.PIN
        or plan["earlier"] != digest(run.FIT)
        or plan["score"] != game.stamp(raw.tolist())
        or plan["columns"] != game.stamp(ids.tolist())
        or plan["development"] != DEV_PIN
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
        prior=metrics(corrected(np.zeros_like(prior, dtype=np.float64), prior), raw, prior, gain)
    )
    if summary["prior"]["wins"] != fit.read(p.DEV)["details"]["prior"]["wins"]:
        raise ValueError("Unexpected excluded-fold predictions")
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
        by_seed[str(seed)] = audit.check_trace(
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
                summary[a.label(seed, role)] = metrics(centered(z), raw, prior, gain)
        print("checked", seed, by_seed[str(seed)], flush=True)
    if len(factors) != len(run.SEEDS) * len(a.ARMS):
        raise ValueError("Duplicate training checkpoint")
    return dict(
        version="protected-fit-1",
        study=p.PIN,
        previous_fit=digest(run.FIT),
        previous_check=digest(Path(audit.__file__)),
        rules=plan["rules"],
        development=plan["development"],
        prior=plan["prior"],
        payoff=plan["score"],
        tokens=plan["tokens"],
        plan=plan["plan"],
        rows=n,
        teacher=plan["teacher"],
        training=plan["training"],
        run=item,
        audit=digest(Path(__file__)),
        checks_code=digest(Path(audit.checks.__file__)),
        checks=by_seed,
        training_metrics=summary,
    )
