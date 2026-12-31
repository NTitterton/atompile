"""Reconstruct the ensembles and the action order on each newly visited input, on CPU."""

from __future__ import annotations

import numpy as np

from . import repair_series as series

c = series.ctr
m = c.m
g = series.g
SEEDS = m.SEEDS
MICRO = 16
MODELS = {
    "original": ("old", "league", False),
    "recenter": ("old", "league", True),
    "supervised": ("new", "supervised", True),
    "uniform": ("new", "direct", True),
    "league": ("new", "league", True),
}
SCORES = (
    "base",
    *(f"old-league-{s}" for s in SEEDS),
    *(f"new-{k}" for k in m.old.PLAYERS if k != "base"),
)
BOUND = series.N * len(series.MODEL)


def inputs(words, seen):
    if (
        type(words) is not list
        or words != sorted(set(words))
        or len(words) > BOUND
        or any(w not in seen for w in words)
    ):
        raise ValueError("Use only distinct, ordered installed drawings")
    return [g.prompt(w, seen[w]) for w in words]


def padded(texts):
    if not texts:
        return []
    if len(set(texts)) != len(texts) or len(texts) > BOUND:
        raise ValueError("Pad the new requests once only")
    extra = (-len(texts)) % MICRO
    return texts + [texts[-(len(texts) % MICRO)]] * extra if extra else list(texts)


def extract(data, n):
    if type(n) is not int or not 0 <= n <= BOUND or set(data) != (set(SCORES) if n else set()):
        raise ValueError("Different ensemble or number of readouts")
    return {k: m.old.raw.values(k.partition("-")[2] if "-" in k else k, data[k], n) for k in data}


def decode(words, rule, data):
    """Compute each log probability before excluding actions tried on one policy's path."""
    values = extract(data, len(words))
    orders = {}
    summary = {k: dict(saturated=[0] * len(SEEDS), changed=0, ties=0) for k in MODELS}
    if words != sorted(set(words)):
        raise ValueError("Wrong score order")
    for start in range(0, len(words), m.WIDTH):
        subset = words[start : start + m.WIDTH]
        sl = slice(start, start + len(subset))
        cols = m.legal(subset)
        frozen = np.take_along_axis(values["base"][sl, :64], cols, axis=1)
        prior = rule.scores(subset)
        for w in subset:
            orders[w] = {}
        for key, (family, role, center) in MODELS.items():
            ensemble = []
            info = summary[key]
            for j, seed in enumerate(SEEDS):
                shifted = np.take_along_axis(values[f"{family}-{role}-{seed}"][sl], cols, axis=1)
                raw = m.old.difference(shifted, frozen)
                lp, report = c.correction(raw, prior, center)
                info["saturated"][j] += report["saturated"]
                ensemble.append(lp)
            choice = np.stack(ensemble).mean(0)
            info["changed"] += int(np.sum(choice.argmax(1) != prior.argmax(1)))
            info["ties"] += int(np.sum((choice == choice.max(1, keepdims=True)).sum(1) > 1))
            for w, z in zip(subset, choice, strict=True):
                orders[w][key] = series.descending(z)
    return orders, dict(
        logits=sum(x.size for x in values.values()),
        corrections_per_seed=len(words) * g.ACTIONS,
        policies=summary,
        order=g.stamp(orders),
    )
