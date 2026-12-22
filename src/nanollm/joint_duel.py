"""One simultaneous choice of an installed gear pair and an operating condition."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from .gears import joint_game as board
from .gears import joint_picker as jp

DESIGNER, TESTER = "designer", "tester"


def space():
    # Both policies can see the physical menu including the estimated motions.
    limit = np.finfo(np.float32).max

    def real(shape):
        return spaces.Box(-limit, limit, shape, dtype=np.float32)

    return spaces.Dict(
        dict(
            request=real((len(jp.CONTEXT),)),
            hidden=real((jp.HIDDEN,)),
            candidates=real((8, len(jp.FEATURES))),
            programs=spaces.Box(0, 14, (8,), dtype=np.int16),
            codes=spaces.Box(0, 4, (8, 3), dtype=np.int16),
        )
    )


class JointDuel(ParallelEnv):
    """Zero-sum game. Local action 0 is intact. Actions 1–7 depend on the library."""

    metadata = {"name": "nanollm_joint_duel_v1", "render_modes": [], "is_parallelizable": True}

    @classmethod
    def open(cls, folder, *, sha256, split="train", menu="suggested"):
        return cls(board.Game.open(folder, sha256=sha256, split=split), menu=menu)

    def __init__(self, game, *, menu="suggested"):
        if not isinstance(game, board.Game):
            raise ValueError("Use a measured joint design game")
        self.game = game
        self.menu = menu
        self._programs = np.array(board.library(menu), dtype=np.int16)
        self._codes = np.array([[int(c) for c in code] for code in board.ta.CODES], dtype=np.int16)
        self.possible_agents = [DESIGNER, TESTER]
        self.agents = []
        self._spaces = {agent: space() for agent in self.possible_agents}
        self._actions = {DESIGNER: spaces.Discrete(8), TESTER: spaces.Discrete(4)}
        self._rng = None
        self._row = None

    def action_space(self, agent):
        return self._actions[agent]

    def observation_space(self, agent):
        return self._spaces[agent]

    def _observation(self, terminal=False):
        data = self.game.requests
        i = self._row
        if terminal:
            return {
                k: np.zeros(s.shape, dtype=s.dtype)
                for k, s in self._spaces[DESIGNER].spaces.items()
            }
        return dict(
            request=data.inputs.request[i].copy(),
            hidden=data.inputs.state[i].copy(),
            candidates=data.inputs.assemblies[i, self._programs].copy(),
            programs=self._programs.copy(),
            codes=self._codes[data.actions[i, self._programs]].copy(),
        )

    def reset(self, seed=None, options=None):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)
        options = options or {}
        i = options.get("index")
        self._row = (
            int(self._rng.integers(len(self.game))) if i is None else board.index(i, len(self.game))
        )
        self.agents = self.possible_agents.copy()
        row = self.game.requests.rows[self._row]
        return (
            {agent: self._observation() for agent in self.agents},
            {agent: dict(request_id=row["id"], prompt=row["prompt"]) for agent in self.agents},
        )

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset before playing")
        if set(actions) != set(self.agents):
            raise ValueError("Submit both choices together")
        reward, info = self.game.play(self._row, actions[DESIGNER], actions[TESTER], self.menu)
        state = {agent: self._observation(terminal=True) for agent in self.agents}
        feedback = {DESIGNER: reward, TESTER: -reward}
        end = dict.fromkeys(self.agents, True)
        truncated = dict.fromkeys(self.agents, False)
        details = {
            agent: {k: v.copy() if isinstance(v, list) else v for k, v in info.items()}
            for agent in self.agents
        }
        self.agents = []
        return state, feedback, end, truncated, details

    def close(self):
        self.agents = []


class DesignerEnv(gym.Env):
    """Single-agent interface. Sample the opposing stress before seeing the action."""

    metadata = {"render_modes": []}

    def __init__(self, duel, *, tester=None):
        if not isinstance(duel, JointDuel):
            raise ValueError("Pass a JointDuel instance")
        self.duel = duel
        self.action_space = duel.action_space(DESIGNER)
        self.observation_space = duel.observation_space(DESIGNER)
        self._opponent = None
        if tester is None:
            self._probabilities = np.full((len(duel.game), 4), 0.25)
        else:
            prob = np.asarray(tester, dtype=float)
            if (
                prob.shape != (len(duel.game), 4)
                or (prob < 0).any()
                or not np.isfinite(prob).all()
                or not np.allclose(prob.sum(1), 1.0, rtol=1e-6, atol=1e-8)
            ):
                raise ValueError("Supply one probability distribution per request")
            self._probabilities = prob / prob.sum(1, keepdims=True)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        views, infos = self.duel.reset(seed=int(self.np_random.integers(1 << 62)), options=options)
        self._opponent = int(self.np_random.choice(4, p=self._probabilities[self.duel._row]))
        return views[DESIGNER], infos[DESIGNER]

    def step(self, action):
        views, rewards, end, truncated, info = self.duel.step(
            {DESIGNER: action, TESTER: self._opponent}
        )
        return (
            views[DESIGNER],
            rewards[DESIGNER],
            end[DESIGNER],
            truncated[DESIGNER],
            info[DESIGNER],
        )

    def close(self):
        self.duel.close()
