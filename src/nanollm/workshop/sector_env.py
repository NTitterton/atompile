"""A training game for equal-composition carbon edits and free-rim tests."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from atompile import sector_tables as table
from atompile import sectors as g

DESIGNER, TESTER = "designer_0", "tester_0"
WIDTH = {DESIGNER: 6, TESTER: 8}


def view(row):
    x = g.observe(row)
    return {
        k: dict(
            parent=np.array([x["mass_Da"], x["score_milli"]], dtype=np.int32),
            options=np.array(x["options"], dtype=np.int32),
        )
        for k in WIDTH
    }


class SectorDuel(ParallelEnv):
    """One simultaneous action per agent. No evaluation draws are accessible."""

    metadata = {"name": "nanollm_sectors_v1", "render_modes": [], "is_parallelizable": True}

    def __init__(self, source=table.DIRECTORY, *, sha256=None):
        self._rows = {r["id"]: r for r in table.training(source, sha256=sha256)}
        self.ids = tuple(self._rows)
        self._rng = np.random.default_rng()
        self.possible_agents = list(WIDTH)
        self._actions = {k: spaces.Discrete(v) for k, v in WIDTH.items()}
        self._spaces = {
            k: spaces.Dict(
                parent=spaces.Box(0, 500000, (2,), np.int32),
                options=spaces.Box(-9999999, 9999999, (6, len(g.FIELDS)), np.int32),
            )
            for k in WIDTH
        }
        self.close()

    def action_space(self, agent):
        return self._actions[agent]

    def observation_space(self, agent):
        return self._spaces[agent]

    def reset(self, seed=None, options=None):
        self.close()
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options is None:
            options = {}
        if not isinstance(options, dict) or "split" in options:
            raise ValueError("Only training games are supported")
        if "id" in options:
            uid = options["id"]
            if not isinstance(uid, str) or uid not in self._rows:
                raise ValueError("Unknown train game")
        else:
            uid = self.ids[int(self._rng.integers(len(self.ids)))]
        self._row = self._rows[uid]
        self.agents = list(self.possible_agents)
        return view(self._row), {
            k: dict(id=uid, prompt=self._row["prompt"], actions=alphabet)
            for k, alphabet in ((DESIGNER, g.LETTERS), (TESTER, g.SECTORS))
        }

    def step(self, actions):
        row = self._row
        if row is None:
            raise RuntimeError("Reset before choosing")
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
            raise ValueError("Expected one legal action per player")
        i, j = int(actions[DESIGNER]), int(actions[TESTER])
        letter = g.LETTERS[i]
        bits = row["passed"][i]
        reward = float(g.matrix(row["passed"])[i, j])
        o = row["options"][i]
        info = dict(
            id=row["id"],
            letter=letter,
            sector=j,
            selected_pass=bool(bits[j]),
            all_pass=all(bits),
            uniform_score=row["score"][i],
            change_ppm=float(g.changes(row["stiffness_A2"])[i, j]),
            remove=o["remove"],
            fill=o["fill"],
            body_carbons=table.apply(row, letter),
            carbon_sha256=o["carbon_sha256"],
            pair_mDa=row["pair_mDa"],
        )
        self.close()
        return (
            view(row),
            {DESIGNER: reward, TESTER: -reward},
            dict.fromkeys(WIDTH, True),
            dict.fromkeys(WIDTH, False),
            {k: deepcopy(info) for k in WIDTH},
        )

    def close(self):
        self.agents = []
        self._row = None
