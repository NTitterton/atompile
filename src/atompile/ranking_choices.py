"""Recover design choices from raw GPT-OSS readouts on CPU.

Original logits use the Sectors vocabulary. For individual requests store
the base's A,B and eight digits, a designer's A,B, or a tester's digits.
The six entries of each new view are always in canonical numerical order.
All returned choices use the original physical option indices.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import edit_ranking as rank
from . import sector_results as prior

game = rank.game
PLAYERS = prior.PLAYERS
DESIGNERS = tuple(k for k in PLAYERS if not k.endswith("-tester"))
TESTERS = tuple(k for k in PLAYERS if k.endswith("-tester"))
VIEWS = ("original", *rank.VIEWS)
RULES = (*prior.RULES, "ordinal")


def values(x, shape):
    with np.errstate(over="ignore"):
        y = np.asarray(x)
        if isinstance(x, list) and any(
            type(v) not in (int, float) for v in np.asarray(x, dtype=object).flat
        ):
            raise ValueError("Expected numerical logits")
        z = y.astype(np.float32)
    if (
        y.dtype.kind not in "if"
        or z.shape != shape
        or not np.isfinite(z).all()
        or not np.array_equal(y, z)
    ):
        raise ValueError("Expected exact, finite float32 readouts")
    return z


def compress(z, name):
    """Preserve all scores involved in decisions, discarding unused logits."""
    if name not in PLAYERS or z.ndim != 3 or z.shape[1:] != (6, 14):
        raise ValueError("Expected registered role and grouped logits")
    if name == "base":
        return np.concatenate([z[:, :, :2], z[:, :, 6:]], axis=2)
    return z[:, :, 6:] if name in TESTERS else z[:, :, :2]


def aggregate(raw, name, n):
    """The only mean here is over options, separately for each digit."""
    if name not in PLAYERS or type(n) is not int or n < 1:
        raise ValueError("Wrong role or row count")
    width = 10 if name == "base" else 8 if name in TESTERS else 2
    x = values(raw, (n, 6, width))
    parts = []
    with np.errstate(over="ignore"):
        if name in DESIGNERS:
            parts.append(x[:, :, 0] - x[:, :, 1])
        if name == "base" or name in TESTERS:
            parts.append(x[:, :, -8:].mean(1, dtype=np.float64).astype(np.float32))
    z = np.concatenate(parts, axis=1)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite edit score")
    return z


def project(name, obs, raw):
    n = len(obs)
    if name not in VIEWS or set(raw) != set(PLAYERS) or not n:
        raise ValueError("Expected all players")
    if name == "original":
        return {
            key: values(raw[key], (n, 14 if key == "base" else 8 if key in TESTERS else 6))
            for key in PLAYERS
        }
    return {key: aggregate(raw[key], key, n) for key in PLAYERS}


def reorder(x, base, role):
    if role in TESTERS:
        with np.errstate(over="ignore"):
            q = x - base[:, 6:]
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite digit difference")
        return q
    return x[:, :6]


def permutation_check(order, scores, decisions, digits):
    """Verify every one of the 720 input permutations.

    Scatter the actual designer scores into the permuted slots and gather
    the winner by score then canonical rank. Testers use the mean of
    digit logits after restoring the same canonical sequence.
    """
    if sorted(order.tolist()) != list(range(6)):
        raise ValueError("Invalid order")
    where = rank.PERMUTATIONS
    ranks = np.argsort(order)[where]
    to_sorted = np.argsort(ranks, axis=1)
    physical = np.take_along_axis(where, to_sorted, axis=1)
    if not (physical == order).all():
        raise ValueError("Changed physical mapping")
    displayed = scores[:, ranks]
    best = displayed == displayed.max(2, keepdims=True)
    slot = np.where(best, ranks[None, :, :], 6).argmin(2)
    winner = where[np.arange(len(where)), slot]
    if not np.array_equal(winner, np.broadcast_to(decisions[:, None], winner.shape)):
        raise ValueError("Designer changed under relabelling")
    # The raw digits for the base and every tester have a shared last axis.
    # Verify restoration before reducing. This also fixes the summation order.
    joined = digits[ranks]
    restored = joined[np.arange(len(where))[:, None], to_sorted]
    if not (restored == digits).all():
        raise ValueError("Tester inputs changed under relabelling")
    return len(where)


def describe(name, obs, raw):
    z = project(name, obs, raw)
    n = len(obs)
    order = (
        np.array([rank.ordering(o) for o in obs])
        if name != "original"
        else np.tile(np.arange(6), (n, 1))
    )
    choices = {}
    for key, x in z.items():
        winner = reorder(x, z["base"], key).argmax(1)
        if key in DESIGNERS:
            winner = order[np.arange(n), winner]
        choices[key] = winner.tolist()
    # Independent CPU check of all role scores, including float32 residuals.
    canonical = {
        key: (np.argsort(order, axis=1)[np.arange(n), ids].tolist() if key in DESIGNERS else ids)
        for key, ids in choices.items()
    }
    prior.check_models(
        dict(logits={k: v.tolist() for k, v in z.items()}, choices=canonical), "ordered", n
    )
    permutations = 0
    if name != "original":
        edits = np.stack([z[key][:, :6] for key in DESIGNERS], axis=1)
        selected = np.column_stack([choices[k] for k in DESIGNERS])
        digits = np.concatenate(
            [np.asarray(raw[key], np.float32)[:, :, -8:] for key in ("base", *TESTERS)], axis=2
        )
        permutations = sum(
            permutation_check(*args) for args in zip(order, edits, selected, digits, strict=True)
        )
    return dict(
        choices=choices,
        orders_verified=permutations,
        active_logits=sum(np.size(v) for v in raw.values()),
        ties={
            k: int(((z[k][:, :6] == z[k][:, :6].max(1, keepdims=True)).sum(1) > 1).sum())
            for k in DESIGNERS
        },
    )


def policies(name, obs, raw, summary):
    if describe(name, obs, raw) != summary:
        raise ValueError("Different ranking decisions or accounting")
    z = project(name, obs, raw)
    probabilities = {}
    for key in TESTERS:
        q = reorder(z[key], z["base"], key).astype(float)
        p = np.exp(q - q.max(1, keepdims=True))
        probabilities[key] = p / p.sum(1, keepdims=True)
    return {
        k: prior.indices(v, len(obs), 8 if k in TESTERS else 6)
        for k, v in summary["choices"].items()
    }, probabilities


def duplicates(observations, view):
    """Return physical row, edit pairs for equal question texts, preserving order."""
    if view not in VIEWS:
        raise ValueError("Unknown view")
    seen = defaultdict(list)
    for i, obs in enumerate(observations):
        if view == "original":
            seen[game.prompt(obs)].append([i, None])
        else:
            for j in range(6):
                seen[rank.prompt(obs, j, view)].append([i, j])
    return [v for v in seen.values() if len(v) > 1]


def controls(obs, training):
    ridge = object.__new__(game.Rules)
    ordinal = object.__new__(rank.Ordinal)
    for model, key, width in [(ridge, "ridge", 26), (ordinal, "ordinal", 34)]:
        z = np.asarray(training[key])
        if z.shape != (width,) or z.dtype.kind != "f" or not np.isfinite(z).all():
            raise ValueError("Incorrect regression coefficients")
        model.weights = z
    return {**ridge.controls(obs), "ordinal": [ordinal.predict(o) for o in obs]}
