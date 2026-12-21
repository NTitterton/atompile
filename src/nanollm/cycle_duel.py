"""Optional PettingZoo interface for the training-only AtomPile Cycle Play dataset."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from .gears.cycle_game import COUNT, Competition
from .gears.screen import COLUMNS
from .rl import PLAYERS, Moves, _index, _space, _view


class CycleDuel(ParallelEnv):
    """Play a simultaneous one-step match. Each action indexes the current five proposals."""

    metadata = {"name": "nanollm_cycle_v1", "render_modes": [], "is_parallelizable": True}

    @classmethod
    def open(cls, folder, *, sha256):
        return cls(Competition.open(folder, sha256=sha256))

    def __init__(self, game):
        if not isinstance(game, Competition):
            raise TypeError("Expected a Cycle Play competition")
        self.possible_agents = list(PLAYERS)
        self.agents = []
        self._rng = None
        self._game = game
        self._actions = {a: Moves(COUNT) for a in PLAYERS}
        self._spaces = {a: _space(COUNT, 1) for a in PLAYERS}
        for space in self._spaces.values():
            space["logp"] = spaces.Box(-np.finfo(np.float64).max, 0.0, (COUNT,), dtype=np.float64)
            space["short"] = spaces.Box(
                -np.finfo(np.float64).max,
                np.finfo(np.float64).max,
                (COUNT, len(COLUMNS)),
                dtype=np.float64,
            )

    def observation_space(self, agent):
        return self._spaces[agent]

    def action_space(self, agent):
        return self._actions[agent]

    def reset(self, seed=None, options=None):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)
        opts = options or {}
        self._index = (
            _index(opts["index"], len(self._game))
            if "index" in opts
            else int(self._rng.integers(len(self._game)))
        )
        self.agents = list(PLAYERS)
        return self._views(), self._info()

    def _views(self):
        q = self._game.requests[self._index]
        active = int(bool(self.agents))
        codes = np.asarray(q.codes, dtype=np.int16).reshape(COUNT, 1)
        views = {}
        for name in PLAYERS:
            v = _view(q.prompt if active else "", codes, np.full(COUNT, active, np.int8), active)
            v["logp"] = np.asarray(q.logp, dtype=np.float64)
            v["short"] = np.asarray(q.short, dtype=np.float64)
            views[name] = v
        return views

    def _info(self, utilities=None):
        key = self._game.requests[self._index].id
        infos = {a: dict(request_id=key) for a in PLAYERS}
        if utilities is not None:
            for a, v in zip(PLAYERS, utilities, strict=True):
                infos[a]["utility"] = v
        return infos

    def _action(self, agent, index):
        if not self.agents:
            raise RuntimeError("Reset the contest before submitting actions")
        return _index(index, self.action_space(agent).n)

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset the contest before submitting actions")
        if set(actions) != set(PLAYERS):
            raise ValueError("Submit exactly one simultaneous action per player")
        scores, values = self._game.match(
            self._index, *(self._action(a, actions[a]) for a in PLAYERS)
        )
        self.agents = []
        return (
            self._views(),
            dict(zip(PLAYERS, scores, strict=True)),
            dict.fromkeys(PLAYERS, True),
            dict.fromkeys(PLAYERS, False),
            self._info(values),
        )

    def close(self):
        self.agents = []
