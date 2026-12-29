"""One simultaneous proposal and start selection in a measured training game."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from atompile import rebuild_game as game
from atompile import shim_game

DESIGNER, TESTER = "designer_0", "tester_0"
WIDTH = {DESIGNER: 6, TESTER: 8}


def observations(row):
    site = np.asarray([row["installation"][k] for k in game.AXES], dtype=np.float32)
    site[0] /= 7
    machines = np.empty((7, 4), np.float32)
    for j, b in enumerate(row["machines"]):
        machines[j, 0] = b["s8_mask"] / 1023
        for k, name in enumerate(("span", "axial"), 1):
            lo, hi = shim_game.settings()["design"][name]
            machines[j, k] = 2 * (b[name] - lo) / (hi - lo) - 1
        machines[j, 3] = b["clock"] / 15
    return {
        a: dict(
            site=site.copy(), machines=machines.copy(), feedback=np.array(row["feedback"], np.int8)
        )
        for a in WIDTH
    }


class RebuildDuel(ParallelEnv):
    """A one-step game. A complete draft makes every proposal a no-op."""

    metadata = {"name": "nanollm_rebuild_v1", "render_modes": [], "is_parallelizable": True}

    def __init__(self, source=game.DIRECTORY, *, sha256=None):
        self._rows = {r["id"]: r for r in game.training(source, sha256=sha256)}
        self.ids = tuple(self._rows)
        self._rng = np.random.default_rng()
        self.possible_agents = list(WIDTH)
        self._actions = {k: spaces.Discrete(v) for k, v in WIDTH.items()}
        self._spaces = {
            k: spaces.Dict(
                site=spaces.Box(-1, 1, (6,), np.float32),
                machines=spaces.Box(-1, 1, (7, 4), np.float32),
                feedback=spaces.MultiBinary(8),
            )
            for k in WIDTH
        }
        self.close()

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
            raise ValueError("Only Rebuild training games are available")
        if "id" in options:
            key = options["id"]
            if not isinstance(key, str) or key not in self._rows:
                raise ValueError("Unknown Rebuild training game")
        else:
            key = self.ids[int(self._rng.integers(len(self.ids)))]
        self._row = self._rows[key]
        self.agents = list(self.possible_agents)
        return observations(self._row), {
            k: dict(id=key, prompt=self._row["prompt"], actions=letters)
            for k, letters in ((DESIGNER, shim_game.CODES), (TESTER, "01234567"))
        }

    def step(self, actions):
        r = self._row
        if r is None:
            raise RuntimeError("Reset the game before playing")
        if (
            not isinstance(actions, dict)
            or actions.keys() != WIDTH.keys()
            or any(
                isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, np.integer))
                or not 0 <= v < WIDTH[k]
                for k, v in actions.items()
            )
        ):
            raise ValueError("Supply one legal action per player")
        i, j = int(actions[DESIGNER]), int(actions[TESTER])
        kept = int(game.retained(r)[i])
        bits = r["passed"][kept]
        retry = not all(r["feedback"])
        reward = float(game.matrix(r)[i, j])
        info = dict(
            id=r["id"],
            proposed=game.MOVES[i + 1],
            retried=retry,
            retry_passed=list(r["passed"][i + 1]) if retry else None,
            installed=game.MOVES[kept],
            launches=16 if retry else 8,
            drive=shim_game.STARTS[j // 4],
            case=shim_game.CASES[j % 4],
            selected_pass=bool(bits[j]),
            all_pass=all(bits),
            uniform_score=r["score"][kept],
            request=game.request(r["installation"], game.MOVES[kept]),
        )
        self.close()
        return (
            observations(r),
            {DESIGNER: reward, TESTER: -reward},
            dict.fromkeys(WIDTH, True),
            dict.fromkeys(WIDTH, False),
            {k: deepcopy(info) for k in WIDTH},
        )

    def close(self):
        self.agents = []
        self._row = None
