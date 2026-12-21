"""Optional PettingZoo and Gymnasium interfaces to two measured design games.

The drive-only standard-library player remains in nanollm.drive_game.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from atompile.resources import DRIVE_PREVIEW

from . import drive_game as drive
from .library import arena

PLAYERS = ("left", "right")
WIDTH = 4096
DRIVE_CODES = np.asarray([[int(k)] for k in drive.ACTIONS], dtype=np.int16)
DRIVE_CODES.flags.writeable = False


class Moves(spaces.Discrete):
    """A discrete menu whose default random sampler respects the current player's turns."""

    available = None

    def sample(self, mask=None, probability=None):
        if mask is None and probability is None:
            mask = self.available
        return super().sample(mask=mask, probability=probability)


def text(observation):
    """Decode the current player's UTF-8 prompt. No prompt remains at termination."""
    return observation["observation"].tobytes().rstrip(b"\0").decode("utf-8")


def codes(observation, action):
    """Turn a discrete action into one placement token or five assembly tokens."""
    i = _index(action, len(observation["codes"]))
    return tuple(f"{v:03d}" for v in observation["codes"][i])


def _index(index, n):
    if (
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        or not 0 <= int(index) < n
    ):
        raise ValueError(f"Choose one integer index in 0..{n - 1}")
    return int(index)


def _space(n, width):
    return spaces.Dict(
        {
            "observation": spaces.Box(0, 255, (WIDTH,), dtype=np.uint8),
            "codes": spaces.Box(0, 999, (n, width), dtype=np.int16),
            "action_mask": spaces.MultiBinary(n),
            "remaining": spaces.Discrete(6),
        }
    )


def _view(prompt, menu, mask, remaining):
    raw = prompt.encode("utf-8")
    if len(raw) > WIDTH or b"\0" in raw:
        raise ValueError("Cannot encode this prompt without truncation")
    packed = np.zeros(WIDTH, dtype=np.uint8)
    packed[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return dict(observation=packed, codes=menu.copy(), action_mask=mask, remaining=remaining)


def _drive_input(source, sha256):
    source = Path(source)
    if source.is_dir():
        manifest = source / "manifest.json"
        if sha256 is not None and arena.sha256(manifest) != sha256:
            raise ValueError("Different AtomPile manifest")
        key = "environment/drive.json.gz"
        sha256 = json.loads(manifest.read_bytes())["files"][key]["sha256"]
        source = source / key
    return drive.load(source, sha256=sha256)


class Duel(ParallelEnv):
    """A simultaneous zero-sum contest on one randomly sampled request per reset."""

    metadata = {"name": "nanollm_duel_v1", "render_modes": [], "is_parallelizable": True}

    @classmethod
    def drive(cls, source=None, *, split="play", budget=5, sha256=None):
        """Use the bundled preview, an explicit drive archive or a local snapshot."""
        if split not in drive.SPLITS:
            raise ValueError("Expected train, play, validation or test")
        if source is None:
            source = DRIVE_PREVIEW
            if sha256 is None:
                receipt = source.with_name(source.name + ".receipt.json")
                sha256 = json.loads(receipt.read_bytes())["sha256"]
        rows = _drive_input(source, sha256)[split]
        return cls(rows, budget=budget)

    @classmethod
    def library(cls, source, *, split="play", sha256=None, powered=False):
        return cls(arena.Arena.open(source, split, sha=sha256, powered=powered))

    def __init__(self, games, *, budget=None):
        self.possible_agents = list(PLAYERS)
        self.agents = []
        self._rng = None
        self._match = None
        if isinstance(games, arena.Arena):
            if budget is not None and (type(budget) is not int or budget != 1):
                raise ValueError("One move per assembly contest")
            self._library = games
            self._rows = games.observations
            self.budget = 1
            self.split = games.split
            n, width = arena.N, 5
        else:
            self._library = None
            self._rows = tuple(games)
            if not self._rows or not all(isinstance(r, drive.Record) for r in self._rows):
                raise ValueError("Expected measured drive requests or an assembly arena")
            self.split = self._rows[0].role
            if self.split not in drive.SPLITS or any(r.role != self.split for r in self._rows):
                raise ValueError("Do not mix game splits")
            self._match = drive.DriveDuel(budget=5 if budget is None else budget)
            self.budget = self._match.budget
            n, width = len(drive.ACTIONS), 1
        self.size = len(self._rows)
        self._actions = {a: Moves(n) for a in PLAYERS}
        self._spaces = {a: _space(n, width) for a in PLAYERS}

    def observation_space(self, agent):
        return self._spaces[agent]

    def action_space(self, agent):
        return self._actions[agent]

    def reset(self, seed=None, options=None):
        if seed is not None or self._rng is None:
            self._rng, _ = seeding.np_random(seed)
        options = options or {}
        k = (
            _index(options["index"], self.size)
            if "index" in options
            else int(self._rng.integers(self.size))
        )
        self._row = self._rows[k]
        self.agents = list(PLAYERS)
        if self._match is not None:
            self._views = self._match.reset(self._row)
        else:
            self._codes = np.asarray(self._row.programs, dtype=np.int16)
        return self._observations(), self._info()

    def _observations(self):
        if self._match is None:
            active = int(bool(self.agents))
            return {
                a: _view(
                    self._row.prompt if active else "",
                    self._codes,
                    np.full(arena.N, active, np.int8),
                    active,
                )
                for a in PLAYERS
            }
        result = {}
        for a, v in zip(PLAYERS, self._views, strict=True):
            legal = set(v.legal)
            mask = np.asarray([k in legal for k in drive.ACTIONS], np.int8)
            self._actions[a].available = mask.copy()
            result[a] = _view(v.prompt, DRIVE_CODES, mask, v.remaining)
        return result

    def _info(self, outcome=None):
        if self._match is None:
            info = {a: dict(request_id=self._row.request_id) for a in PLAYERS}
            if outcome is not None:
                for a, u in zip(PLAYERS, outcome.utility, strict=True):
                    info[a]["utility"] = u
            return info
        info = {}
        for a, v in zip(PLAYERS, self._views, strict=True):
            info[a] = dict(request_id=v.id)
            if v.history:
                info[a].update(
                    last=v.history[-1].line,
                    utility=v.best.robust,
                    best=v.best.code,
                    passed=v.best.passed,
                )
        return info

    def _action(self, agent, index):
        if not self.agents:
            raise RuntimeError("Reset the contest before submitting actions")
        i = _index(index, self.action_space(agent).n)
        if (
            self._match is not None
            and drive.ACTIONS[i] not in self._views[PLAYERS.index(agent)].legal
        ):
            raise ValueError("Repeated placement")
        return i

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset the contest before submitting actions")
        if set(actions) != set(PLAYERS):
            raise ValueError("Submit exactly one simultaneous action per player")
        left, right = (self._action(a, actions[a]) for a in PLAYERS)
        if self._match is not None:
            self._views, scores, done = self._match.step(drive.ACTIONS[left], drive.ACTIONS[right])
            outcome = None
        else:
            outcome = self._library.step(self._row, left, right)
            scores, done = outcome.reward, True
        if done:
            self.agents = []
        return (
            self._observations(),
            dict(zip(PLAYERS, scores, strict=True)),
            dict.fromkeys(PLAYERS, done),
            dict.fromkeys(PLAYERS, False),
            self._info(outcome),
        )

    def close(self):
        self.agents = []


def uniform(view, rng):
    """Sample an unused action on the rival's own mask."""
    return int(rng.choice(np.flatnonzero(view["action_mask"])))


class Against(gym.Env):
    """Give a Gymnasium learner the left side. Pass only private observations to the rival."""

    metadata = {"render_modes": []}

    def __init__(self, duel, opponent=uniform):
        self.duel = duel
        self.opponent = opponent
        self.observation_space = duel.observation_space("left")
        self.action_space = duel.action_space("left")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        observations, infos = self.duel.reset(seed=seed, options=options)
        if seed is not None or not hasattr(self, "_rival_rng"):
            self._rival_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        self._right = observations["right"]
        self._mask = observations["left"]["action_mask"].astype(bool)
        return observations["left"], infos["left"]

    def action_masks(self):
        """Return a fresh boolean array for learners with invalid-action masking."""
        if not self.duel.agents:
            raise RuntimeError("Reset the contest before reading its mask")
        return self._mask.copy()

    def step(self, action):
        self.duel._action("left", action)
        rival = self.opponent(self._right, self._rival_rng)
        obs, rewards, done, cut, infos = self.duel.step({"left": action, "right": rival})
        self._right = obs["right"]
        self._mask = obs["left"]["action_mask"].astype(bool)
        return obs["left"], rewards["left"], done["left"], cut["left"], infos["left"]

    def close(self):
        self.duel.close()
