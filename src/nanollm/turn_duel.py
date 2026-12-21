"""Play the Full Turns placement game with a simultaneous one-step PettingZoo interface."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from atompile.snapshot import Snapshot

from .gears import coordinate_inputs as coords
from .gears import turn_arrays as ta
from .rl import DRIVE_CODES, PLAYERS, Moves, _index, _space, _view


def real(shape):
    limit = np.finfo(np.float32).max
    return spaces.Box(-limit, limit, shape, dtype=np.float32)


def training_data(folder, sha256, horizon, role, states):
    if role not in ("train", "play"):
        raise ValueError("Use a fitting role for learning")
    source = Snapshot(folder, sha256=sha256)
    game = ta.Game.open(source, role, horizon=horizon)
    hidden = None
    if states:
        table = ta.read(source, role, "states")
        hidden = ta.unpack("states", table, [r["id"] for r in game.questions])["hidden"]
    return game, hidden


class TurnDuel(ParallelEnv):
    """Both agents choose from all 75 placements. A complete match takes one step."""

    metadata = {"name": "nanollm_full_turns_v1", "render_modes": [], "is_parallelizable": True}

    @classmethod
    def open(cls, folder, *, sha256, horizon="cycles", role="play", states=False):
        """Read prompts and rewards for a fitting role. No validation or test data is needed."""
        game, hidden = training_data(folder, sha256, horizon, role, states)
        return cls(game, hidden=hidden)

    @classmethod
    def from_machines(cls, folder, *, role="play"):
        """Play all 75 positions under the two-pitch conditions from the original Machines v1."""
        from .gears.machine_turns import game

        return cls(game(folder, role=role))

    def __init__(self, game, *, hidden=None):
        if not isinstance(game, ta.Game):
            raise TypeError("Expected measured Full Turns episodes")
        if any(r.get("cohort") not in ("train", "play") for r in game.questions):
            raise ValueError("Use a fitting role for learning")
        if hidden is not None:
            if hidden.shape != (len(game), ta.WIDTH):
                raise ValueError("Different prompt count")
            ta.signature(hidden)
        self._game = game
        self._hidden = hidden
        self._rng = None
        self.possible_agents = list(PLAYERS)
        self.agents = []
        self._actions = {a: Moves(ta.N) for a in PLAYERS}
        self._spaces = {a: _space(ta.N, 1) for a in PLAYERS}
        for space in self._spaces.values():
            space["request"] = real((len(coords.REQUEST_FEATURES),))
            space["moves"] = real((ta.N, len(coords.MOVE_FEATURES)))
            if hidden is not None:
                space["hidden"] = real((ta.WIDTH,))

    def action_space(self, agent):
        return self._actions[agent]

    def observation_space(self, agent):
        return self._spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)
        opts = options or {}
        n = len(self._game)
        index = _index(opts["index"], n) if "index" in opts else int(self._rng.integers(n))
        row = self._game.questions[index]
        parsed = coords.parse(row["prompt"])
        if parsed.mesh != row["mesh"]:
            raise ValueError("Wrong gear pair")
        self._index = index
        self.agents = list(PLAYERS)
        self._id = row["id"]
        views = {}
        for agent in PLAYERS:
            obs = _view(row["prompt"], DRIVE_CODES, np.ones(ta.N, np.int8), 1)
            obs.update(request=parsed.values.copy(), moves=parsed.moves(True))
            if self._hidden is not None:
                obs["hidden"] = self._hidden[index].copy()
            views[agent] = obs
        return views, {a: dict(request_id=self._id) for a in PLAYERS}

    def _action(self, agent, index):
        if not self.agents:
            raise RuntimeError("Reset the contest before submitting actions")
        return _index(index, self.action_space(agent).n)

    def step(self, actions):
        if set(actions) != set(PLAYERS):
            raise ValueError("Need simultaneous moves from both players")
        picks = [self._action(p, actions[p]) for p in PLAYERS]
        codes = [ta.CODES[i] for i in picks]
        scores, utilities = self._game.match(self._index, *codes)
        observations = {}
        info = {}
        for p, i, code, u in zip(PLAYERS, picks, codes, utilities, strict=True):
            take = (self._index, i)
            info[p] = dict(
                request_id=self._id,
                code=code,
                utility=u,
                passed=self._game.passed[take].tolist(),
                delivery=self._game.delivery[take].tolist(),
            )
            obs = _view("", DRIVE_CODES, np.zeros(ta.N, np.int8), 0)
            for key in ("request", "moves", "hidden"):
                if key in self._spaces[p].spaces:
                    obs[key] = np.zeros(self._spaces[p][key].shape, np.float32)
            observations[p] = obs
        self.agents = []
        return (
            observations,
            dict(zip(PLAYERS, scores, strict=True)),
            dict.fromkeys(PLAYERS, True),
            dict.fromkeys(PLAYERS, False),
            info,
        )

    def close(self):
        self.agents = []
