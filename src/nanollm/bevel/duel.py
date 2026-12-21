"""A simultaneous design and load selection game with measured two-way rewards."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from .control_data import MotorGame
from .game import Game, action

DESIGNER, TESTER = "designer", "tester"


class BearingDuel(ParallelEnv):
    """Each player chooses once before either sees the other's action."""

    metadata = {"name": "nanollm_bearing_duel_v1", "render_modes": [], "is_parallelizable": True}

    backend = Game
    limit = 2.0

    @classmethod
    def open(cls, folder, *, sha256, expected=False):
        return cls(cls.backend.open(folder, sha256=sha256), expected=expected)

    def __init__(self, game=None, *, expected=False):
        if game is None:
            game = Game()
        if not isinstance(game, self.backend) or type(expected) is not bool:
            raise ValueError("Expected a measured bearing game and a boolean reward mode")
        self._game = game
        self.expected = expected
        self._rng = None
        self.possible_agents = [DESIGNER, TESTER]
        self.agents = []
        n, m = game.game.shape
        self._actions = {DESIGNER: spaces.Discrete(n), TESTER: spaces.Discrete(m)}
        self._spaces = {}
        for agent in self.possible_agents:
            case_space = spaces.Box(-1000.0, 1000.0, game.cases.shape, dtype=np.float32)
            menu = (
                spaces.Box(-self.limit, self.limit, game.designs.shape, dtype=np.float32)
                if agent == DESIGNER
                else spaces.Box(0, len(game.cases) - 1, game.pairs.shape, dtype=np.int32)
            )
            self._spaces[agent] = spaces.Dict(dict(cases=case_space, menu=menu))

    def observation_space(self, agent):
        return self._spaces[agent]

    def action_space(self, agent):
        return self._actions[agent]

    def _views(self):
        return {
            who: dict(
                cases=self._game.cases.astype(np.float32),
                menu=(
                    self._game.designs.astype(np.float32)
                    if who == DESIGNER
                    else self._game.pairs.copy()
                ),
            )
            for who in self.possible_agents
        }

    def reset(self, seed=None, options=None):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)
        self.agents = self.possible_agents.copy()
        return self._views(), {agent: {} for agent in self.agents}

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset before selecting the next mounting")
        if set(actions) != set(self.agents):
            raise ValueError("Submit both moves at once")
        i = action(actions[DESIGNER], self._game.game.shape[0])
        j = action(actions[TESTER], self._game.game.shape[1])
        if self.expected:
            reward = self._game.pay(i, j)
            backend = dict(pair=tuple(map(int, self._game.pairs[j])))
        else:
            reward, backend = self._game.play(i, j, self._rng)
        info = {agent: dict(design=i, tester=j, **backend) for agent in self.agents}
        pay = {DESIGNER: reward, TESTER: -reward}
        terminated = dict.fromkeys(self.agents, True)
        truncated = dict.fromkeys(self.agents, False)
        self.agents = []
        return self._views(), pay, terminated, truncated, info

    def close(self):
        self.agents = []


class ControlDuel(BearingDuel):
    """Choose a geometry and feedback law before drawing a four-launch installation."""

    metadata = {"name": "nanollm_control_duel_v1", "render_modes": [], "is_parallelizable": True}
    backend = MotorGame
    limit = 10.0

    def __init__(self, game, *, expected=False):
        if game is None:
            raise ValueError("Provide the measured control training table")
        super().__init__(game, expected=expected)
