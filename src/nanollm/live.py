"""Live, five-field gear design in PettingZoo and Gymnasium, without a training runtime."""

from __future__ import annotations

import json
from contextlib import AbstractContextManager

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from atompile.resources import DRIVE_PREVIEW

from . import demo, rl
from .gears.kinetic import STATES
from .synthesis.design import validate
from .synthesis.portable import PortableDuel

STATUS = ("unused", *STATES, "travel")
GOALS = ("delivery", "tracking", "reaction")
FIELDS = ("driver", "follower", "spacing", "axial", "clock")
SCORES = ("reward", "utility", "nominal", "worst")
CONDITIONS = ("state", "passed", "delivery", "reaction_nn")
_CUTS = 44


def _indices(codes, action):
    if not isinstance(action, (tuple, list, np.ndarray)) or np.shape(action) != (5,):
        raise ValueError("Submit five integer menu indices")
    idx = tuple(rl._index(x, len(row)) for x, row in zip(action, codes, strict=True))
    if any(row[j] < 0 for j, row in zip(idx, codes, strict=True)):
        raise ValueError("Unavailable code in this field")
    return idx


def program(view, action):
    """Decode five menu indices to the corresponding three-digit assembly codes."""
    idx = _indices(view["codes"], action)
    return tuple(f"{row[j]:03d}" for j, row in zip(idx, view["codes"], strict=True))


def action_for(view, tokens):
    """Encode a human or model proposal without assuming cut IDs are consecutive."""
    if not isinstance(tokens, (list, tuple)) or len(tokens) != 5:
        raise ValueError("Expected five three-digit assembly codes")
    result = []
    for row, token in zip(view["codes"], tokens, strict=True):
        if (
            not isinstance(token, str)
            or len(token) != 3
            or not token.isascii()
            or not token.isdigit()
        ):
            raise ValueError("Expected three-digit codes including leading zeros")
        indices = np.flatnonzero(row == int(token))
        if len(indices) != 1:
            raise ValueError(f"Unavailable assembly code {token}")
        result.append(int(indices[0]))
    return np.asarray(result, dtype=np.int64)


def uniform(view, rng):
    """Sample one valid index per field, including on an eight-tooth follower."""
    return np.array(
        [rng.integers(np.count_nonzero(row >= 0)) for row in view["codes"]], dtype=np.int64
    )


class Programs(spaces.MultiDiscrete):
    """Handle the concatenated Gym action mask and the tuple form of MultiDiscrete."""

    available = None

    def sample(self, mask=None, probability=None):
        if mask is None and probability is None:
            mask = self.available
        if isinstance(mask, np.ndarray):
            if mask.ndim != 1 or len(mask) != self.nvec.sum():
                raise ValueError("Expected a flat mask over the five menus")
            mask = tuple(np.split(mask, np.cumsum(self.nvec)[:-1]))
        return super().sample(mask=mask, probability=probability)


def _space(rounds, conditions, n):
    return spaces.Dict(
        {
            "observation": spaces.Box(0, 255, (rl.WIDTH,), dtype=np.uint8),
            "brief": spaces.Box(-2000, 2000, (10,), dtype=np.float32),
            "codes": spaces.Box(-1, 499, (5, _CUTS), dtype=np.int16),
            "action_mask": spaces.MultiBinary(int(n)),
            "remaining": spaces.Discrete(rounds + 1),
            "programs": spaces.Box(-1, 499, (rounds, 5), dtype=np.int16),
            "scores": spaces.Box(-2, 2, (rounds, len(SCORES)), dtype=np.float32),
            "tests": spaces.Box(
                -1,
                np.finfo(np.float32).max,
                (rounds, conditions, len(CONDITIONS)),
                dtype=np.float32,
            ),
        }
    )


def _view(v, req, rounds, conditions, limits):
    raw = v.prompt.encode("utf8")
    if len(raw) > rl.WIDTH or b"\0" in raw:
        raise ValueError("Cannot encode this assembly prompt")
    text = np.zeros(rl.WIDTH, dtype=np.uint8)
    text[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    a, b = (int(k[1:]) for k in req.window.pair.split("-"))
    brief = np.array(
        [
            a,
            b,
            req.window.span,
            req.window.axial,
            req.load,
            req.pitch,
            req.support,
            *(req.goal == g for g in GOALS),
        ],
        dtype=np.float32,
    )
    codes = np.full((5, _CUTS), -1, dtype=np.int16)
    masks = []
    for i, (menu, n) in enumerate(zip(v.fields, limits, strict=True)):
        if not 0 < len(menu) <= n:
            raise ValueError("Rotor fields differ from the action space")
        codes[i, : len(menu)] = [int(code) for code in menu]
        masks.append((np.arange(n) < (0 if v.done else len(menu))).astype(np.int8))
    history = np.full((rounds, 5), -1, dtype=np.int16)
    tests = np.zeros((rounds, conditions, len(CONDITIONS)), dtype=np.float32)
    scores = np.zeros((rounds, len(SCORES)), dtype=np.float32)
    for i, record in enumerate(v.history):
        history[i] = [int(code) for code in record.codes]
        scores[i] = [getattr(record, name) for name in SCORES]
        for j, (status, passed, delivery, reaction) in enumerate(
            zip(record.status, record.passed, record.delivery, record.reaction, strict=True)
        ):
            tests[i, j] = (
                STATUS.index(status),
                passed,
                -1 if delivery is None else delivery,
                -1 if reaction is None else reaction,
            )
    if not np.isfinite(tests).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite feedback")
    return dict(
        observation=text,
        brief=brief,
        codes=codes,
        action_mask=np.concatenate(masks),
        remaining=v.remaining,
        programs=history,
        scores=scores,
        tests=tests,
    )


class LiveDuel(ParallelEnv, AbstractContextManager):
    """Play simultaneous programs on the CPU. Close or use as a context manager.

    Supply one brief, an iterable of briefs, or use the example installed in the
    wheel. The five action components index the current observation's menus.
    """

    metadata = {"name": "nanollm_live_v1", "render_modes": [], "is_parallelizable": True}

    def __init__(self, requests=None, *, rounds=1, powered=False, full_cycle=False, workers=2):
        if requests is None:
            requests = json.loads((DRIVE_PREVIEW.parents[2] / demo.BRIEF).read_bytes())
        if isinstance(requests, dict):
            requests = [requests]
        self._requests = tuple(validate(r) for r in requests)
        if not self._requests:
            raise ValueError("Provide at least one operating request")
        self.size = len(self._requests)
        self._game = PortableDuel(
            rounds=rounds, workers=workers, powered=powered, full_cycle=full_cycle
        )
        self._rounds = rounds
        self._conditions = 4 if powered else 3
        clock = max(int(req.window.pair.split("-")[1][1:]) for req in self._requests)
        self._limits = (_CUTS, _CUTS, 9, 7, clock)
        self.possible_agents = list(rl.PLAYERS)
        self.agents = []
        self._rng = None
        self._views = None
        self._spaces = {a: _space(rounds, self._conditions, sum(self._limits)) for a in rl.PLAYERS}
        self._actions = {a: Programs(self._limits) for a in rl.PLAYERS}

    def action_space(self, agent):
        return self._actions[agent]

    def observation_space(self, agent):
        return self._spaces[agent]

    def reset(self, seed=None, options=None):
        if self._rng is None or seed is not None:
            self._rng, _ = seeding.np_random(seed)
        options = options or {}
        i = (
            rl._index(options["index"], self.size)
            if "index" in options
            else int(self._rng.integers(self.size))
        )
        run_seed = options.get("disturbance_seed", seed)
        if run_seed is None:
            run_seed = int(self._rng.integers(2**63))
        req = self._requests[i]
        self._views = self._game.reset(req.record(), seed=run_seed)
        self._current = i
        self.agents = list(rl.PLAYERS)
        return self._describe()

    def _describe(self):
        obs = {}
        infos = {}
        for agent, v in zip(rl.PLAYERS, self._views, strict=True):
            obs[agent] = _view(
                v, self._requests[self._current], self._rounds, self._conditions, self._limits
            )
            self._actions[agent].available = obs[agent]["action_mask"].copy()
            info = dict(index=self._current)
            if v.history:
                t = v.history[-1]
                info.update(
                    codes=t.codes,
                    utility=t.utility,
                    passed=t.passed,
                    status=t.status,
                    delivery=t.delivery,
                    reaction_nn=t.reaction,
                )
            infos[agent] = info
        return obs, infos

    def _action(self, agent, index):
        if not self.agents:
            raise RuntimeError("Reset the live match before submitting programs")
        fields = self._views[rl.PLAYERS.index(agent)].fields
        if not isinstance(index, (tuple, list, np.ndarray)) or np.shape(index) != (5,):
            raise ValueError("Choose five integer field indices")
        return tuple(m[rl._index(k, len(m))] for k, m in zip(index, fields, strict=True))

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset before a new live match")
        if set(actions) != set(rl.PLAYERS):
            raise ValueError("Submit one complete program from each player")
        moves = [self._action(a, actions[a]) for a in rl.PLAYERS]
        self._views, rewards, done = self._game.step(*moves)
        if done:
            self.agents = []
        obs, infos = self._describe()
        return (
            obs,
            dict(zip(rl.PLAYERS, rewards, strict=True)),
            dict.fromkeys(rl.PLAYERS, done),
            dict.fromkeys(rl.PLAYERS, False),
            infos,
        )

    def against(self, opponent=uniform):
        """Give a Gymnasium learner the left side and a private view to the rival."""
        return rl.Against(self, opponent=opponent)

    def audit(self):
        return self._game.audit()

    def export(self, player, dest, *, round_index=None):
        return self._game.export(player, dest, round_index=round_index)

    def close(self):
        self._game.close()
        self.agents = []
        self._views = None

    def __exit__(self, *exc):
        self.close()
