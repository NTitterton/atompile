"""A simultaneous, one-step PettingZoo game on the public Two Cuts practice table."""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from atombench.transfer import lines
from atompile import cut_prompt as prompt
from atompile.practice import parse

DESIGNER, INSPECTOR = "designer_0", "inspector_0"
PLAYERS = (DESIGNER, INSPECTOR)
ACTIONS = tuple("".join(x) for x in product("0123", repeat=2))
OPENINGS = tuple(range(16))
PIN = "60739f5737eb988f3fa26d6c3fecd6882ce15411ef28fa08c68d9802465f702a"
LIMIT = 6_000_000
DIVISOR = 8_000_000


def _read(source):
    if isinstance(source, bytes):
        data = source
    else:
        path = Path(source)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
            raise ValueError("Need the exported practice file")
        with path.open("rb") as stream:
            data = stream.read(LIMIT + 1)
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Expected the unchanged Two Cuts practice.jsonl")
    result = {}
    for i, raw in enumerate(data.splitlines()):
        row = parse(raw)
        key = prompt.ident("train", i)
        word = row["drawing"]
        prompt.holes(word)
        if row["id"] != key or row["divisor"] != DIVISOR or tuple(row["payoffs"]) != ACTIONS:
            raise ValueError("Different practice task or order")
        score = np.array([row["payoffs"][k] for k in ACTIONS])
        if (
            score.shape != (16, 16)
            or score.dtype != np.int64
            or score.min() < 0
            or score.max() > DIVISOR
        ):
            raise ValueError("Need the full practice rewards")
        score.flags.writeable = False
        result[key] = word, score
    if len(result) != prompt.SIZES["train"]:
        raise ValueError("Practice panel is incomplete")
    return result


def observation(drawing):
    """Read the rim in site order, with X encoded as 4 and Y as 5."""
    prompt.holes(drawing)
    return np.array(["0123XY".index(c) for c in drawing], dtype=np.int64)


def rewards(table, i, j, mode):
    """Expected one-step rewards conditional on the two sampled actions."""
    cell = int(table[i, j])
    regret = int(table[:, j].max()) - cell
    total = int(table[i].sum())
    if mode == "training":
        column = int(table[:, j].max()) * 16 - int(table[:, j].sum())
        # For each player mix only the opponent's action with uniform play.
        designer = (3 * total + 16 * cell) / (64 * DIVISOR)
        inspector = (column + 48 * regret) / (64 * DIVISOR)
    elif mode == "opening":
        designer = cell / DIVISOR
        inspector = regret / DIVISOR
    else:
        raise ValueError("Choose training or opening rewards")
    return {DESIGNER: designer, INSPECTOR: inspector}, dict(
        score=total / (16 * DIVISOR),
        local=cell / DIVISOR,
        regret=regret / DIVISOR,
        credit=total,
        opening_credit=cell,
        opening_regret=regret,
    )


class TwoCuts(ParallelEnv):
    """Only the 1,920 training drawings are accepted. Both roles choose independently."""

    metadata = {"name": "nanollm_two_cuts_v1", "render_modes": [], "is_parallelizable": True}

    def __init__(self, practice, *, mode="training"):
        if mode not in ("training", "opening"):
            raise ValueError("Choose training or opening rewards")
        self.mode = mode
        self._rows = _read(practice)
        self.ids = tuple(self._rows)
        self._rng = np.random.default_rng()
        self.possible_agents = list(PLAYERS)
        self._actions = {k: spaces.Discrete(16) for k in PLAYERS}
        self._observations = {k: spaces.MultiDiscrete([6] * 16) for k in PLAYERS}
        self.close()

    @classmethod
    def from_archive(cls, db, *, mode="training"):
        """Use the games/train table from a verified Five Brakes snapshot."""
        from atompile import five_brakes

        raw = lines(
            dict(
                id=r.id,
                drawing=r.drawing,
                divisor=DIVISOR,
                payoffs=dict(zip(ACTIONS, r.openings, strict=True)),
            )
            for r in five_brakes.games(db, "train")
        )
        return cls(raw, mode=mode)

    def observation_space(self, agent):
        return self._observations[agent]

    def action_space(self, agent):
        return self._actions[agent]

    def _observe(self):
        word, _ = self._rows[self._key]
        return {k: observation(word) for k in PLAYERS}

    def reset(self, seed=None, options=None):
        self.close()
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options is None:
            options = {}
        if not isinstance(options, dict) or "split" in options:
            raise ValueError("Use only a practice id")
        if "id" in options:
            key = options["id"]
            if type(key) is not str or key not in self._rows:
                raise ValueError("Unknown practice drawing")
        else:
            key = self.ids[int(self._rng.integers(len(self.ids)))]
        self._key = key
        self.agents = list(PLAYERS)
        word, _ = self._rows[key]
        return self._observe(), {
            k: dict(
                id=key,
                drawing=word,
                prompt=prompt.instructions(word, k == INSPECTOR),
                actions=ACTIONS if k == DESIGNER else OPENINGS,
            )
            for k in PLAYERS
        }

    def step(self, actions):
        if self._key is None:
            raise RuntimeError("Call reset before each simultaneous move")
        if (
            not isinstance(actions, dict)
            or actions.keys() != set(PLAYERS)
            or any(
                isinstance(a, (bool, np.bool_))
                or not isinstance(a, (int, np.integer))
                or not 0 <= a < 16
                for a in actions.values()
            )
        ):
            raise ValueError("Give each player one integer action from 0 through 15")
        i, j = (int(actions[k]) for k in PLAYERS)
        word, table = self._rows[self._key]
        earned, info = rewards(table, i, j, self.mode)
        answer = ACTIONS[i]
        info.update(
            id=self._key,
            drawing=word,
            answer=answer,
            opening=j,
            completed=word.replace("X", answer[0]).replace("Y", answer[1]),
        )
        observations = self._observe()
        self.close()
        return (
            observations,
            earned,
            dict.fromkeys(PLAYERS, True),
            dict.fromkeys(PLAYERS, False),
            {k: info.copy() for k in PLAYERS},
        )

    def close(self):
        self.agents = []
        self._key = None
