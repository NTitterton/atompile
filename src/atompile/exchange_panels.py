"""Validate complete legal action tables for the Open Exchange game."""

from __future__ import annotations

import numpy as np

from . import open_exchange as api

SEEDS = (2731503, 2731504, 2731505)
ARMS = ("supervised", "direct", "league", "tester")
VIEWS = ("original", "reverse")
DESIGNERS = ("base", *(f"{role}-{s}" for s in SEEDS for role in ARMS[:3]))
TESTERS = tuple(f"tester-{s}" for s in SEEDS)
CONTROLS = ("first", "estimate", "binned", "linear")
FAILED = -1_000_001
MAX = 1 << 50
COLUMNS = 16


def validate(gains, n):
    """One signed parts-per-million reading per sector in each orientation."""
    x = np.asarray(gains)
    if (
        type(n) is not int
        or not 1 <= n <= api.MAX_PAIRS
        or x.shape != (n, COLUMNS)
        or x.dtype.kind != "i"
        or np.any(x < FAILED)
        or np.any(x >= MAX)
        or np.any((x == FAILED).any(axis=1) != (x == FAILED).all(axis=1))
    ):
        raise ValueError("Invalid gain table")
    return x.astype(np.int64, copy=False)


def bounded(gains):
    x = np.asarray(gains, dtype=np.float64)
    return np.where(x == FAILED, -1.0, x / (2000.0 + np.abs(x)))


def best(gains):
    values = validate(gains, len(gains))
    return [int(np.argmax(values[:, s : s + 8].min(axis=1))) for s in (0, 8)]


def game(gains, rotated=False):
    values = validate(gains, len(gains))
    if type(rotated) is not bool:
        raise ValueError("Choose one angular origin")
    points = bounded(values[:, 8:] if rotated else values[:, :8])
    return (points + points.min(axis=1, keepdims=True)) * 0.5


def check_group(data, names, limits):
    if not isinstance(data, dict) or set(data) != set(names):
        raise ValueError("Incomplete participant set")
    for values in data.values():
        if (
            not isinstance(values, list)
            or len(values) != len(limits)
            or any(
                type(index) is not int or not 0 <= index < limit
                for index, limit in zip(values, limits, strict=True)
            )
        ):
            raise ValueError("Expected one legal decision per drawing")


def deployed(answers, rows):
    """Exactly the moves that require a direct test solve, across both presentations."""
    limits = [len(r["pairs"]) for r in rows]
    if (
        not limits
        or not isinstance(answers, dict)
        or set(answers) != {"controls", *VIEWS}
        or any(not 1 <= x <= api.MAX_PAIRS for x in limits)
    ):
        raise ValueError("Missing game or presentation")
    choices = answers["controls"]
    check_group(choices, CONTROLS, limits)
    if any(choices["first"]):
        raise ValueError("First control changed")
    decisions = list(choices.values())
    for view in VIEWS:
        part = answers[view]
        if not isinstance(part, dict) or set(part) != {"designers", "testers"}:
            raise ValueError("Missing roles")
        check_group(part["designers"], DESIGNERS, limits)
        check_group(part["testers"], TESTERS, [8] * len(limits))
        decisions += list(part["designers"].values())
    return [sorted(set(agenda)) for agenda in zip(*decisions, strict=True)]
