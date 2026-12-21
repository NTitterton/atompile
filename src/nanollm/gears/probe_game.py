"""Briefs and readings available to the five-probe designer. Full rotations stay separate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import coordinate_inputs as coords
from . import turn_arrays as ta

CALLS = 5
TRIALS = 36
WIDTH = 2 * TRIALS + 3
MODES = ("geometry", "joint")
SEEDS = (617, 1279, 8029)
STAGES = ("supervised", "direct", "league")


def readings(short):
    score = short["league"]
    y = short["delivery"]
    passed = short["passed"]
    if (
        y.ndim != 3
        or y.shape[1:] != (ta.N, TRIALS)
        or y.shape != passed.shape
        or passed.dtype != np.bool_
        or score.shape != y.shape[:2]
        or not np.isfinite(score).all()
        or (np.abs(score) > 1.00000001).any()
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (y > 1.01000001).any()
        or y[~passed].any()
    ):
        raise ValueError("Invalid two-pitch measurements")
    return np.concatenate(
        [passed, y, score[..., None], passed.mean(-1, keepdims=True), y.mean(-1, keepdims=True)],
        axis=2,
        dtype=np.float32,
    )


@dataclass(frozen=True)
class Inputs:
    """The signal bank is held by the environment. Players receive one row per query."""

    questions: tuple
    request: np.ndarray
    moves: np.ndarray
    signals: np.ndarray
    hidden: np.ndarray | None

    @classmethod
    def make(cls, questions, short, hidden=None):
        rows = tuple(questions)
        if (
            not rows
            or len({q["id"] for q in rows}) != len(rows)
            or any(
                q["id"] != ta.fingerprint(q["prompt"])
                or not q["prompt"].startswith(f"Drive {q['mesh']}. ")
                for q in rows
            )
        ):
            raise ValueError("Wrong prompts")
        if hidden is not None:
            ta.signature(hidden)
            if hidden.shape != (len(rows), ta.WIDTH):
                raise ValueError("Misaligned prompt states")
        x, m = coords.batch([r["prompt"] for r in rows], True)
        y = readings(short)
        if y.shape != (len(rows), ta.N, WIDTH):
            raise ValueError("Missing readings")
        return cls(rows, x, m, y, hidden)

    @classmethod
    def open(cls, source, role, *, states=True):
        rows = ta.read(source, role, "prompts").to_pylist()
        ids = [r["id"] for r in rows]
        short = ta.unpack("short", ta.read(source, role, "short"), ids)
        state = (
            ta.unpack("states", ta.read(source, role, "states"), ids)["hidden"] if states else None
        )
        return cls.make(rows, short, state)

    def __len__(self):
        return len(self.questions)

    def identity(self):
        return dict(
            order=ta.array_key(np.array([r["id"] for r in self.questions], dtype="S64")),
            request=ta.array_key(self.request),
            moves=ta.array_key(self.moves),
            signals=ta.array_key(self.signals),
            hidden=ta.signature(self.hidden) if self.hidden is not None else None,
        )

    def training(self, game, role):
        if (
            role not in ("train", "play")
            or any(r["cohort"] != role for r in self.questions)
            or self.questions != game.questions
            or game.delivery.shape != (len(self), ta.N, 4)
        ):
            raise ValueError("Use matching fitting prompts and the separate full-cycle grades")


def mask(history):
    if (
        len(history) > CALLS
        or any(type(i) is not int or not 0 <= i < ta.N for i in history)
        or len(set(history)) != len(history)
    ):
        raise ValueError("The five probes must be different legal moves")
    eligible = np.ones(ta.N, np.int8)
    eligible[list(history)] = 0
    return eligible if len(history) < CALLS else 1 - eligible
