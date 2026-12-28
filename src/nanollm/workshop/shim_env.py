"""A simultaneous PettingZoo match for an installer and a start tester."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from atompile import shim_game as game

DESIGNER, TESTER = "designer_0", "tester_0"
WIDTH = {DESIGNER: 6, TESTER: 8}


def observations(row):
    physical = row["installation"]
    coords = np.asarray([physical[k] for k in game.AXES], dtype=np.float32)
    coords[0] /= 7
    options = np.empty((6, 3), dtype=np.float32)
    for i, b in enumerate(row["machines"]):
        for j, key in enumerate(("span", "axial")):
            lo, hi = game.settings()["design"][key]
            options[i, j] = 2 * (b[key] - lo) / (hi - lo) - 1
        options[i, 2] = b["clock"] / 15
    return {a: dict(machines=options.copy(), site=coords.copy()) for a in WIDTH}


class ShimDuel(ParallelEnv):
    """Use all six letter codes, including equal placements. No test or repeat access."""

    metadata = {"name": "nanollm_shims_v1", "render_modes": [], "is_parallelizable": True}

    def __init__(self, source=game.DIRECTORY, *, sha256=None):
        self._rows = {r["id"]: r for r in game.training(source, sha256=sha256)}
        self.ids = tuple(self._rows)
        self._rng = np.random.default_rng()
        self.possible_agents = list(WIDTH)
        self._actions = {k: spaces.Discrete(v) for k, v in WIDTH.items()}
        self._spaces = {
            k: spaces.Dict(
                machines=spaces.Box(-1, 1, (6, 3), np.float32),
                site=spaces.Box(-1, 1, (6,), np.float32),
            )
            for k in WIDTH
        }
        self.agents = []
        self._row = None

    def observation_space(self, agent):
        return self._spaces[agent]

    def action_space(self, agent):
        return self._actions[agent]

    def reset(self, seed=None, options=None):
        self.close()
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options is None:
            options = {}
        if not isinstance(options, dict) or "split" in options:
            raise ValueError("Only training games are available")
        if "id" in options:
            key = options["id"]
            if not isinstance(key, str) or key not in self._rows:
                raise ValueError("Unknown Shims training game")
        else:
            key = self.ids[int(self._rng.integers(len(self.ids)))]
        self._row = self._rows[key]
        self.agents = list(self.possible_agents)
        public = {
            k: dict(id=key, prompt=self._row["prompt"], actions=letters)
            for k, letters in ((DESIGNER, game.CODES), (TESTER, "01234567"))
        }
        return observations(self._row), public

    def step(self, actions):
        r = self._row
        if r is None:
            raise RuntimeError("Reset before playing")
        if (
            not isinstance(actions, dict)
            or actions.keys() != WIDTH.keys()
            or any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not 0 <= v < WIDTH[k]
                for k, v in actions.items()
            )
        ):
            raise ValueError("Supply one legal action per player")
        i, j = int(actions[DESIGNER]), int(actions[TESTER])
        wins = r["passed"][i]
        reward = 0.5 * int(all(wins)) + 0.5 * wins[j]
        info = dict(
            id=r["id"],
            mounting=game.CODES[i],
            drive=game.STARTS[j // 4],
            case=game.CASES[j % 4],
            selected_pass=bool(wins[j]),
            all_pass=all(wins),
            uniform_score=r["score"][i],
            request=game.request(r, game.CODES[i]),
        )
        obs = observations(r)
        self.close()
        return (
            obs,
            {DESIGNER: reward, TESTER: -reward},
            dict.fromkeys(WIDTH, True),
            dict.fromkeys(WIDTH, False),
            {k: deepcopy(info) for k in WIDTH},
        )

    def close(self):
        self.agents = []
        self._row = None
