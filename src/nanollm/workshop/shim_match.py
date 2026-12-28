"""Measure committed policies, using installations as the independent units."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import shim_audit as audit
from . import shim_fit as fit
from . import shims


def interval(diff, samples):
    if (
        diff.ndim != 1
        or samples.ndim != 2
        or samples.shape[1] != len(diff)
        or not np.isfinite(diff).all()
    ):
        raise ValueError("Bootstrap must keep the entire installation together")
    estimate = diff[samples].mean(1)
    center = float(diff.mean())
    lo, hi = np.percentile(estimate, shims.settings()["analysis"]["percentiles"])
    return dict(mean=center, low=float(lo), high=float(hi))


def forecast(logits, n):
    """Reconstruct the action and mixed strategy for each tester and the designer moves."""
    if any(not np.isfinite(v).all() for v in logits.values()):
        raise ValueError("Invalid saved score")
    saved = {k: torch.tensor(v, dtype=torch.float32) for k, v in logits.items()}
    raw, chosen = audit.decisions(saved, n)
    if raw != logits:
        raise ValueError("Unexpected precision in the saved scores")
    probs = []
    for seed in shims.settings()["fit"]["seeds"]:
        key = fit.name(seed, "tester")
        residual = audit.tester(saved[key].numpy(), saved["base"].numpy())
        probs.append(np.exp(audit.logp(residual)))
    return chosen, np.stack(probs)


def score_matrix(bits):
    outcome = bits.astype(float)
    complete = outcome.min(2)
    return complete / 2 + outcome.mean(2) / 2


def summarize(bits, work, probs, indices):
    """Keep every seed's actions paired with that seed's tester and site settings."""
    n = len(bits)
    seeds = probs.shape[0]
    if (
        indices.shape != (seeds, n)
        or work.shape != (n, 6)
        or bits.shape != (n, 6, 8)
        or probs.shape != (seeds, n, 8)
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= 6)
        or np.any(probs < 0)
        or not np.allclose(probs.sum(-1), 1)
        or not np.isfinite(work).all()
    ):
        raise ValueError("Mismatched actions, testers or work")
    anchor = score_matrix(bits)
    selected = bits[np.arange(n), indices]
    credit = work[np.arange(n), indices]
    passed = selected.astype(float)
    complete = passed.min(-1)
    joint = (complete + passed.mean(2)) * 0.5
    if not np.array_equal(joint, anchor[np.arange(n), indices]):
        raise ValueError("Policy selection failed")
    mixed = (passed * probs).sum(2)
    attack = np.take_along_axis(passed, probs.argmax(2)[:, :, None], axis=2)[:, :, 0]
    freq = np.bincount(indices.ravel(), minlength=6)
    shuffled = anchor @ (freq / freq.sum())
    by_start = passed.mean((0, 1))
    stats = dict(
        counts=freq.tolist(),
        score=float(joint.mean()),
        by_seed=joint.mean(1).tolist(),
        complete=complete.sum(1).astype(int).tolist(),
        passed=passed.sum((1, 2)).astype(int).tolist(),
        speed=passed[:, :, :4].sum((1, 2)).astype(int).tolist(),
        torque=passed[:, :, 4:].sum((1, 2)).astype(int).tolist(),
        speed_complete=passed[:, :, :4].min(2).sum(1).astype(int).tolist(),
        torque_complete=passed[:, :, 4:].min(2).sum(1).astype(int).tolist(),
        start_pass=by_start.tolist(),
        lowest_start_pass=float(by_start.min()),
        mean_work=float(credit.mean()),
        uniform_reassignment=float(shuffled.mean()),
        matched_gain=float((joint - shuffled).mean()),
        tester=dict(
            uniform_start_pass=float(passed.mean()),
            mixed_start_pass=float(mixed.mean()),
            greedy_start_pass=float(attack.mean()),
            mixed_score=float((complete + mixed).mean() / 2),
            greedy_score=float((complete + attack).mean() / 2),
        ),
    )
    return stats, joint.mean(0), complete.mean(0), joint.mean(0) - shuffled


def grouped(doc, tag, n):
    seeds = shims.settings()["fit"]["seeds"]
    full = shims.schedule("test")["count"]
    values = doc[tag]
    chosen, prob = forecast(values["logits"], full)
    if values["choices"] != chosen:
        raise ValueError("Changed choice for held-out installation")
    d = {
        role: np.array([chosen[fit.name(s, role)][:n] for s in seeds]) for role in fit.POLICIES[:3]
    }
    d["base"] = np.tile(chosen["base"][:n], (len(seeds), 1))
    return d, prob[:, :n]


def paired(bits, work, d, prob, alternate, samples):
    table, rows, complete = {}, {}, {}
    for k, indices in d.items():
        item, rows[k], complete[k], diff = summarize(bits, work, prob, indices)
        table[k] = dict(**item, matching=interval(diff, samples))
    scoreboard = score_matrix(bits)
    rows["uniform"] = scoreboard.mean(1)
    best = scoreboard.max(1)
    complete["uniform"] = bits.min(2).mean(1)
    references = dict(
        uniform=float(rows["uniform"].mean()),
        oracle=float(best.mean()),
        possible_all=int((best == 1).sum()),
    )
    pairs = {}
    for a, b in [
        ("league", k)
        for k in (
            "supervised",
            "direct",
            "base",
            "fixed",
            "adjusted",
            "best",
            "neighbors",
            "uniform",
        )
    ] + [("direct", "supervised"), ("adjusted", "fixed"), ("D", "A"), ("E", "B"), ("F", "C")]:
        pairs[f"{a}-{b}"] = dict(
            score=interval(rows[a] - rows[b], samples),
            complete=interval(complete[a] - complete[b], samples),
        )
    full = {}
    for key, choices in alternate.items():
        value = scoreboard[np.arange(len(bits)), choices]
        full[key] = dict(
            changes=int((d[key] != choices).sum()),
            score=float(value.mean()),
            difference=float((value - rows[key]).mean()),
        )
    return dict(results=table, references=references, paired=pairs, alternate=full)


def analyze(doc, panel, labels):
    cfg = shims.settings()
    n = len(labels)
    count = cfg["panels"][panel]["count"]
    if panel not in shims.PANELS[1:] or n != count:
        raise ValueError("Incomplete evaluation panel")
    bits = fit.verdicts(labels)
    work = np.asarray([[r["work"] for r in group] for group in labels])
    d, prob = grouped(doc, "scores", n)
    alternate, other = grouped(doc, "alternate", n)
    for key, idx in doc["controls"].items():
        d[key] = np.tile(idx[:n], (len(prob), 1))
    for i, k in enumerate(shims.CODES):
        d[k] = np.full((len(prob), n), i)
    oracle = score_matrix(bits).argmax(1)
    d["oracle"] = np.tile(oracle, (len(prob), 1))
    opts = cfg["analysis"]
    samples = np.random.default_rng(opts["seed"]).integers(0, n, (opts["draws"], n))
    metrics = paired(bits, work, d, prob, alternate, samples)
    return dict(
        rows=n,
        choices=fingerprint({k: v.tolist() for k, v in d.items()}),
        repeated_actions=6 * n - shims.schedule(panel)["integrations"],
        tester=dict(
            mean_peak=float(prob.max(2).mean()),
            alternate_changes=int((prob.argmax(2) != other.argmax(2)).sum()),
            choices=np.bincount(prob.argmax(2).ravel(), minlength=8).tolist(),
        ),
        **metrics,
    )


def report(root, sha256, *, data=None):
    shims.locked(sha256)
    doc = fit.read(shims.SEAL)
    if doc["run"]["fit"] != digest(fit.prefix.POLICY):
        raise ValueError("Different fitted model")
    panels = {}
    for panel in shims.PANELS[1:]:
        if data is None:
            stamp, labels = shims.run(root, panel, sha256=sha256)
        else:
            stamp, labels = data[panel]
        if (
            stamp["schedule"] != shims.schedule(panel)
            or stamp["choices"] != sha256
            or stamp["labels"] != fingerprint(labels)
        ):
            raise ValueError("Measurements do not match deployments")
        panels[panel] = dict(stamp=stamp, **analyze(doc, panel, labels))
    return dict(
        protocol=shims.PIN,
        choices=sha256,
        fit=doc["run"]["fit"],
        training=doc["training"],
        analysis=digest(Path(__file__)),
        panels=panels,
        primary=panels["test"]["paired"]["league-supervised"]["score"],
    )
