"""A tester chooses an installation. A designer can make two successive repairs."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from . import features, game
from .env import RepairEnv

TESTER = "tester_0"
DESIGNER = "designer_0"


class RepairDuel(AECEnv):
    """Zero-sum game scored on the best measured machine after two legal edits."""

    metadata = {"name": "nanollm_repair_v1", "render_modes": ["ansi"], "is_parallelizable": False}

    def __init__(self, *, workers=2, render_mode=None):
        super().__init__()
        if render_mode not in (None, "ansi"):
            raise ValueError("Only ansi rendering is available")
        self.render_mode = render_mode
        self.bench = RepairEnv(workers=workers)
        self.count = game.settings()["training"]["offers"]
        self.possible_agents = [TESTER, DESIGNER]
        self.agents = []
        self._action = {
            TESTER: spaces.Discrete(self.count),
            DESIGNER: self.bench.action_space,
        }
        self._observation = {
            TESTER: spaces.Box(-3.0, 3.0, shape=(42 + 7 * self.count,), dtype=np.float32),
            DESIGNER: spaces.Box(-3.0, 3.0, shape=(42 + 4 * 22 + 2,), dtype=np.float32),
        }

    def action_space(self, agent):
        return self._action[agent]

    def observation_space(self, agent):
        return self._observation[agent]

    def observe(self, agent):
        return self._views[agent].copy()

    def reset(self, seed=None, options=None):
        # PettingZoo wrappers may supply unused extra reset options.
        opening = (options or {}).get("opening")
        rng = np.random.default_rng(seed)
        starts = game.openings()
        if opening is None:
            opening = int(rng.integers(len(starts)))
        if type(opening) is not int or opening not in range(len(starts)):
            raise ValueError("Unknown opening")
        self._start = starts[opening]
        self._offers = game.draw(int(rng.integers(2**32)), count=self.count)
        self._views = {
            TESTER: np.asarray(
                [
                    *features.design(self._start.program),
                    *(v for offer in self._offers for v in features.disturbance(offer)),
                ],
                np.float32,
            ),
            DESIGNER: np.zeros(self.observation_space(DESIGNER).shape, np.float32),
        }
        self.agents = list(self.possible_agents)
        self.agent_selection = TESTER
        self.rewards = dict.fromkeys(self.agents, 0.0)
        self._cumulative_rewards = self.rewards.copy()
        self.terminations = dict.fromkeys(self.agents, False)
        self.truncations = dict.fromkeys(self.agents, False)
        self.infos = {
            TESTER: dict(opening=opening, offers=[s.vector for s in self._offers]),
            DESIGNER: {},
        }
        self._skip_agent_selection = None

    def step(self, action):
        if not self.agents:
            raise RuntimeError("Call reset before stepping")
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        if agent == TESTER:
            if isinstance(action, (bool, np.bool_)) or not self.action_space(agent).contains(
                action
            ):
                raise ValueError("Invalid installation index")
            state, info = self.bench.begin(self._start, self._offers[int(action)])
            self.infos[TESTER]["offer"] = int(action)
            done = False
        else:
            state, _, done, _, info = self.bench.step(action)
        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        self._views[DESIGNER] = np.concatenate(
            [
                state["design"],
                state["launches"].ravel(),
                np.asarray([state["attempts"]], np.float32),
                state["best"],
            ]
        )
        self.infos[DESIGNER] = info
        if done:
            chosen = info["session"]["candidates"][info["choice"]]
            score = chosen["summary"]["grade"]
            self.rewards.update({TESTER: -score, DESIGNER: score})
            self.infos[TESTER]["score"] = score
            self.terminations = dict.fromkeys(self.agents, True)
            self.agent_selection = TESTER
        else:
            self.agent_selection = DESIGNER
        self._accumulate_rewards()

    def render(self):
        if self.render_mode != "ansi":
            return None
        if not self.agents:
            return "No active challenge"
        title = f"Opening {self._start.program}"
        if "offer" not in self.infos.get(TESTER, {}) and not self.infos.get(DESIGNER):
            return f"{title}. Choose one of {self.count} installations."
        info = self.infos[DESIGNER]
        if info.get("prompt"):
            return info["prompt"]
        chosen = info["session"]["candidates"][info["choice"]]
        return f"Retained {chosen['build']}, score {chosen['summary']['grade']:.3%}"

    def close(self):
        self.bench.close()
        self.agents = []
