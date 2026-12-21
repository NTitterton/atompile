"""A simultaneous design and load selection game with measured two-way rewards."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from .game import PAIR, SHAPE, Game, action

DESIGNER, TESTER = "designer", "tester"


class BearingDuel(ParallelEnv):
    """Each player chooses once before either sees the other's action."""

    metadata = {"name": "nanollm_bearing_duel_v1", "render_modes": [], "is_parallelizable": True}

    @classmethod
    def open(cls, folder, *, sha256, expected=False):
        return cls(Game.open(folder, sha256=sha256), expected=expected)

    def __init__(self, game=None, *, expected=False):
        if game is None:
            game = Game()
        if not isinstance(game, Game) or type(expected) is not bool:
            raise ValueError("Expected a measured bearing game and a boolean reward mode")
        self._game = game
        self.expected = expected
        self._rng = None
        self.possible_agents = [DESIGNER, TESTER]
        self.agents = []
        self._actions = {DESIGNER: spaces.Discrete(SHAPE[0]), TESTER: spaces.Discrete(len(PAIR))}
        self._spaces = {}
        for agent in self.possible_agents:
            case_space = spaces.Box(-1000.0, 1000.0, (SHAPE[1], 7), dtype=np.float32)
            menu = (
                spaces.Box(-2.0, 2.0, (SHAPE[0], 5), dtype=np.float32)
                if agent == DESIGNER
                else spaces.Box(0, SHAPE[1] - 1, (len(PAIR), 2), dtype=np.int32)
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
        i = action(actions[DESIGNER], SHAPE[0])
        j = action(actions[TESTER], len(PAIR))
        if self.expected:
            reward = self._game.pay(i, j)
            backend = dict(pair=PAIR[j])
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
