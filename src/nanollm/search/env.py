"""Separate the observable design problem from feedback revealed by a simulator call."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from nanollm.posttrain.arena import decode
from nanollm.posttrain.moving_arena import MovingBrief, game_for


@dataclass(frozen=True)
class Request:
    task: str
    prompt: str
    actions: tuple[str, ...]
    brief: object

    @classmethod
    def from_example(cls, example):
        if example.task == "drive":
            spec = MovingBrief(**json.loads(example.details))
        else:
            spec = decode(example)
        return cls(example.task, example.prompt, example.actions, spec)

    def physical(self, action):
        if action not in self.actions:
            raise ValueError("Invalid program")
        return self.brief.physical(action)


@dataclass(frozen=True)
class Feedback:
    nominal: float
    average: float
    worst: float
    fraction: float
    admissible: bool
    utility: float

    def vector(self):
        return (
            self.nominal,
            self.average,
            self.worst,
            self.fraction,
            self.admissible,
            self.utility,
        )


def measurements(game):
    return np.column_stack(
        (
            game.nominal,
            game.scenario.mean(1),
            game.scenario.min(1),
            game.feasible.mean(1),
            game.feasible.all(1),
            game.robust,
        )
    )


def feedback(values):
    v = list(map(float, values))
    if len(v) != 6 or not np.isfinite(v).all() or v[4] not in (0, 1):
        raise ValueError("Invalid measurement")
    return Feedback(*v[:4], bool(v[4]), v[5])


@dataclass(frozen=True)
class State:
    request: Request
    history: tuple[tuple[str, Feedback], ...]
    remaining: int

    @property
    def legal(self):
        if self.remaining == 0:
            return ()
        used = {a for a, _ in self.history}
        return tuple(a for a in self.request.actions if a not in used)

    @property
    def best(self):
        if not self.history:
            return None
        return max(self.history, key=lambda r: r[1].utility)

    @property
    def done(self):
        return self.remaining == 0

    def record(self):
        return dict(
            task=self.request.task,
            prompt=self.request.prompt,
            attempts=[
                dict(code=code, placement=self.request.physical(code), **asdict(value))
                for code, value in self.history
            ],
            remaining=self.remaining,
            best=self.best[0] if self.best else None,
        )


class Episode:
    """One call reveals the stress measurements of one complete design.

    Give only the immutable State to the policy. A pair of episodes has
    independent histories even when the underlying geometry is shared.
    """

    def __init__(self, request, measure, budget=5):
        if (
            type(budget) is not int
            or not 1 <= budget <= len(request.actions)
            or len(set(request.actions)) != len(request.actions)
        ):
            raise ValueError("Invalid action set or episode budget")
        self.state = State(request, (), budget)
        self._measure = measure

    @classmethod
    def from_example(cls, ex, budget=5):
        request = Request.from_example(ex)
        game = game_for(ex)
        if game.actions != ex.actions:
            raise ValueError("Mismatched physical action set")
        table = measurements(game)
        return cls(request, lambda a: feedback(table[request.actions.index(a)]), budget)

    def step(self, action):
        s = self.state
        if s.done:
            raise RuntimeError("No evaluations left")
        if action not in s.legal:
            raise ValueError("A proposal must be a fresh legal placement")
        observation = self._measure(action)
        if not isinstance(observation, Feedback):
            raise ValueError("The measurement function must return Feedback")
        self.state = State(s.request, s.history + ((action, observation),), s.remaining - 1)
        return self.state
