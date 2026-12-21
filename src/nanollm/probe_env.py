"""Five experiments followed by one commitment, with private measurements for each player."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from atompile.snapshot import Snapshot

from .gears import probe_game as search
from .gears import turn_arrays as ta
from .rl import PLAYERS
from .turn_duel import TurnDuel, real


class ProbeDuel(TurnDuel):
    """Use five two-pitch screens. Only the final choice receives a full-cycle reward."""

    metadata = {"name": "nanollm_five_probes_v1", "render_modes": [], "is_parallelizable": True}

    @classmethod
    def open(cls, folder, *, sha256, role="play", states=False):
        if role not in ("train", "play"):
            raise ValueError("Use a fitting split")
        source = Snapshot(folder, sha256=sha256)
        return cls(search.Inputs.open(source, role, states=states), ta.Game.open(source, role))

    @classmethod
    def from_machines(cls, *args, **kwargs):
        raise ValueError("Use Full Turns to obtain the terminal full-cycle rewards")

    def __init__(self, inputs, game):
        inputs.training(game, inputs.questions[0]["cohort"])
        super().__init__(game, hidden=inputs.hidden)
        self._inputs = inputs
        for space in self._spaces.values():
            space["attempts"] = spaces.Box(-1, ta.N - 1, (search.CALLS,), dtype=np.int16)
            space["readings"] = real((search.CALLS, search.WIDTH))

    def _observe(self, p):
        history = self._probes[p]
        own = {
            k: v.copy()
            for k, v in self._original[p].items()
            if k not in ("remaining", "action_mask")
        }
        choices = np.full(search.CALLS, -1, dtype=np.int16)
        readings = np.zeros((search.CALLS, search.WIDTH), dtype=np.float32)
        n = len(history)
        choices[:n] = history
        readings[:n] = self._inputs.signals[self._index, history]
        eligible = search.mask(history)
        self._actions[p].available = eligible.copy()
        own.update(
            remaining=search.CALLS - n, action_mask=eligible, attempts=choices, readings=readings
        )
        return own

    def reset(self, seed=None, options=None):
        self._original, info = super().reset(seed=seed, options=options)
        self._probes = {p: [] for p in PLAYERS}
        return {p: self._observe(p) for p in PLAYERS}, info

    def _action(self, agent, index):
        i = super()._action(agent, index)
        if not search.mask(self._probes[agent])[i]:
            raise ValueError("Choose an untried position, then commit to a tested position")
        return i

    def step(self, actions):
        if set(actions) != set(PLAYERS):
            raise ValueError("Need simultaneous moves from both players")
        picks = {p: self._action(p, actions[p]) for p in PLAYERS}
        if len(self._probes[PLAYERS[0]]) == search.CALLS:
            views, rewards, done, cut, info = super().step(picks)
            for p in PLAYERS:
                self._actions[p].available = None
                views[p].update(
                    attempts=np.full(search.CALLS, -1, dtype=np.int16),
                    readings=np.zeros((search.CALLS, search.WIDTH), dtype=np.float32),
                )
                info[p]["probes"] = [ta.CODES[k] for k in self._probes[p]]
            return views, rewards, done, cut, info
        for p, i in picks.items():
            self._probes[p].append(i)
        return (
            {p: self._observe(p) for p in PLAYERS},
            dict.fromkeys(PLAYERS, 0.0),
            dict.fromkeys(PLAYERS, False),
            dict.fromkeys(PLAYERS, False),
            {p: dict(request_id=self._id, code=ta.CODES[i]) for p, i in picks.items()},
        )
