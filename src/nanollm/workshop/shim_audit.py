"""Independent, CPU-only replay of GPT-OSS training scores and blind decisions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import drive_package, shims
from . import shim_fit as fit
from . import shim_prefix as prefix


def values(raw, shape):
    x = raw.numpy()
    if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Invalid policy scores")
    return x.astype(np.float64)


def logp(z):
    q = z - z.max(1, keepdims=True)
    return q - np.log(np.exp(q).sum(1, keepdims=True))


def units(bits):
    n = bits.sum(-1)
    return n + 8 * (n == 8)


def tester(z, base):
    """The optional eight residual logits are computed before the attacker's softmax."""
    return (z.astype(np.float32) - base[:, 6:].astype(np.float32)).astype(np.float64)


def check_trace(bits, seed, history, trace, anchor, lengths):
    """Reconstruct the simultaneous game on CPU using double-precision probabilities."""
    cfg = shims.settings()["fit"]
    passed = bits.astype(float)
    games = (passed + np.all(passed, axis=2, keepdims=True)) / 2
    if not np.array_equal(games.mean(2) * 16, units(bits)):
        raise ValueError("Different uniform game value")
    expected = set()
    initial = None
    checked, delta, turns = 0, 0.0, 0
    if set(history) != set(fit.POLICIES[:3]):
        raise ValueError("Missing trained designer")
    for role in fit.POLICIES[:3]:
        supervised, duel = role == "supervised", role == "league"
        visits = cfg["supervised_epochs" if supervised else "game_epochs"]
        if len(history[role]) != visits:
            raise ValueError("Wrong number of epochs")
        for e, observed in enumerate(history[role]):
            plan = fit.batches(bits, seed, e, supervised)
            idx = np.concatenate(plan)
            key = f"{role}.epoch{e}"
            expected.add(key)
            raw = values(trace[key], (len(idx), 22 if duel else 6))
            lp = logp(raw[:, :6])
            p = np.exp(lp)
            if supervised:
                scores = units(bits[idx])
                target = scores == scores.max(1, keepdims=True)
                loss = -(lp * target).sum(1) / target.sum(1)
                metrics = {"loss": loss}
            else:
                if not e:
                    start = raw[: len(plan[0]), :6]
                    if not duel:
                        initial = start
                    elif not np.array_equal(start, initial) or np.any(raw[: len(start), 6:14]):
                        raise ValueError(
                            "Branches did not start from a common designer and uniform tester"
                        )
                lq = logp(raw[:, 6:14]) if duel else np.full((len(idx), 8), -math.log(8))
                kl = (p * (lp - logp(anchor[idx]))).sum(1)
                q = np.exp(lq)
                score = np.einsum("ij,ijk,ik->i", p, games[idx], q)
                metrics = dict(loss=-score + cfg["designer_kl"] * kl, reward=score, kl=kl)
                if duel:
                    qkl = (q * (lq + math.log(8))).sum(1)
                    metrics.update(tester_loss=score + cfg["tester_kl"] * qkl, tester_kl=qkl)
                turns += len(idx)
            info = dict(
                updates=len(plan), tokens=int(lengths[idx].sum()), epoch=e + 1, examples=len(idx)
            )
            if set(observed) != set(metrics) | set(info) | {"norms"} or any(
                observed[k] != v for k, v in info.items()
            ):
                raise ValueError("Different batch sizes or input order")
            if len(observed["norms"]) != 1 + duel or not all(
                v >= 0 and math.isfinite(v) for v in observed["norms"]
            ):
                raise ValueError("Inconsistent gradient summaries")
            for k, rows in metrics.items():
                err = abs(float(rows.mean()) - observed[k])
                if not math.isfinite(err) or err > 2e-6:
                    raise ValueError(f"Training objective mismatch for {k}")
                delta = max(err, delta)
            checked += len(idx)
    if set(trace) != expected:
        raise ValueError("Unexpected trajectory entries")
    return dict(examples=checked, games=turns, max_mean_error=delta)


def input_check(panel, run, checkpoints):
    if run["protocol"] != shims.PIN or run["source"] != fit.source():
        raise ValueError("Different model code")
    _, tokens, stamp = prefix.inputs(panel, checkpoints)
    if run["prefix"]["plan"] != stamp:
        raise ValueError("Mismatched input tokens or host code")
    return tokens.lengths.numpy()


def validate_files(folder, record, seed, *, training, activations):
    if (
        record["seed"] != seed
        or record["training"] != training
        or record["activations"] != activations
        or record["source"] != fit.source()
        or set(record["files"])
        != {role + ".safetensors" for role in (*fit.POLICIES, "scores", "trace")}
        or any(digest(folder / k) != v for k, v in record["files"].items())
    ):
        raise ValueError("Missing factors, scores or training trace")
    shapes = drive_package.shapes()
    for role in fit.POLICIES:
        parts = fit.fit.reader(folder / (role + ".safetensors"))
        if (
            parts.keys() != shapes.keys()
            or sum(v.numel() for v in parts.values()) != fit.PARAMETERS
        ):
            raise ValueError("Unexpected projections")
        for k, v in parts.items():
            array = values(v, shapes[k])
            if not array.any():
                raise ValueError("Missing adapter update")


def describe(bits, z):
    units_by_choice = units(bits)
    action = z.argmax(1)
    chosen = units_by_choice[np.arange(len(bits)), action]
    return dict(
        frequency=np.bincount(action, minlength=6).tolist(),
        mean=float(chosen.mean() / 16),
        complete=int((chosen == 16).sum()),
        optimal=int((chosen == units_by_choice.max(1)).sum()),
    )


def report(folder, labels, ck):
    cfg = shims.settings()["fit"]
    seeds = cfg["seeds"]
    rows = fit.read(folder / "fit.json")
    bits = fit.verdicts(labels)
    lengths = input_check("train", rows, ck)
    receipt = fit.read(shims.TRAIN)
    if (
        rows["training"] != digest(shims.TRAIN)
        or set(rows["seeds"]) != set(map(str, seeds))
        or rows["base"] != digest(folder / "base.safetensors")
        or rows["parameters"] != fit.PARAMETERS
        or len(bits) != len(lengths)
        or receipt["labels"] != fingerprint(labels)
        or receipt["schedule"] != shims.schedule("train")
    ):
        raise ValueError("Mismatched training inputs")
    base = fit.fit.reader(folder / "base.safetensors")
    if set(base) != {"base"}:
        raise ValueError("Unexpected frozen baseline")
    original = values(base["base"], (len(bits), 14))
    checks = {}
    summary = {"base": describe(bits, original[:, :6])}
    saved = set()
    for seed in seeds:
        record = rows["seeds"][str(seed)]
        sub = folder / str(seed)
        validate_files(
            sub, record, seed, training=rows["training"], activations=rows["prefix"]["sha256"]
        )
        logits = fit.fit.reader(sub / "scores.safetensors")
        if set(logits) != set(fit.POLICIES):
            raise ValueError("Missing scores")
        scores = {k: values(v, (len(bits), 8 if k == "tester" else 6)) for k, v in logits.items()}
        trace = fit.fit.reader(sub / "trace.safetensors")
        checks[str(seed)] = check_trace(
            bits, seed, record["history"], trace, scores["supervised"], lengths
        )
        for role in fit.POLICIES:
            saved.add(record["files"][role + ".safetensors"])
            if role == "tester":
                q = np.exp(logp(tester(scores[role], original)))
                summary[fit.name(seed, role)] = dict(
                    frequency=np.bincount(q.argmax(1), minlength=8).tolist(),
                    mean_peak=float(q.max(1).mean()),
                )
            else:
                summary[fit.name(seed, role)] = describe(bits, scores[role])
    if len(saved) != len(seeds) * len(fit.POLICIES):
        raise ValueError("Expected separate adapters")
    u = units(bits)
    return dict(
        protocol=shims.PIN,
        training=rows["training"],
        run=rows,
        checks=checks,
        training_metrics=summary,
        rows=len(bits),
        informative=int((u.min(1) != u.max(1)).sum()),
        scores=(u.mean(0) / 16).tolist(),
        oracle=float(u.max(1).mean() / 16),
        audit=digest(Path(__file__)),
    )


def controls(labels, train, test):
    x = np.asarray([s.vector[1:] for s in train], float)
    v = np.asarray([s.vector[1:] for s in test], float)
    size = shims.settings()["analysis"]["neighbors"]
    u = units(fit.verdicts(labels))
    if x.shape != (len(u), 5) or len(x) < size or v.shape != (len(test), 5) or not test:
        raise ValueError("Unmatched control inputs")
    fixed = int(u[:, :3].sum(0).argmax())
    adjusted = int(u[:, 3:].sum(0).argmax()) + 3
    best = int(u.sum(0).argmax())
    neighbors = []
    for row in v:
        order = np.argsort(np.square(x - row).sum(1), kind="stable")[:size]
        neighbors.append(int(u[order].sum(0).argmax()))
    return dict(
        fixed=[fixed] * len(test),
        adjusted=[adjusted] * len(test),
        best=[best] * len(test),
        neighbors=neighbors,
    )


def decisions(scores, n):
    keys = {"base"} | {
        fit.name(seed, role) for seed in shims.settings()["fit"]["seeds"] for role in fit.POLICIES
    }
    if set(scores) != keys:
        raise ValueError("Missing policies")
    raw = {
        key: values(value, (n, 14 if key == "base" else 8 if key.endswith("-tester") else 6))
        for key, value in scores.items()
    }
    choices = {}
    for key, z in raw.items():
        use = tester(z, raw["base"]) if key.endswith("-tester") else z[:, :6]
        choices[key] = use.argmax(1).tolist()
    return {k: v.tolist() for k, v in raw.items()}, choices


def commit(folder, labels, ck):
    prior = fit.read(prefix.POLICY)
    stamp = fit.read(folder / "predict.json")
    lengths = input_check("test", stamp, ck)
    draws = shims.sites()
    if (
        stamp["fit"] != digest(prefix.POLICY)
        or prior["training"] != digest(shims.TRAIN)
        or fingerprint(labels) != fit.read(shims.TRAIN)["labels"]
        or prior["run"]["source"] != stamp["source"]
        or prior["audit"] != digest(Path(__file__))
    ):
        raise ValueError("Different training or prediction setup")
    result = dict(
        protocol=shims.PIN,
        training=prior["training"],
        run=stamp,
        schedule=shims.schedule("test"),
        controls=controls(labels, draws["train"], draws["test"]),
    )
    for tag in ("scores", "alternate"):
        path = folder / (tag + ".safetensors")
        if stamp[tag] != digest(path):
            raise ValueError("Predictions changed")
        scores, choices = decisions(fit.fit.reader(path), len(lengths))
        result[tag] = dict(logits=scores, choices=choices)
    return result
