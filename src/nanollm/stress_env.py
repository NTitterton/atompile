"""A sequential design game. One player places the wheels and the other chooses a stress."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.utils import seeding
from pettingzoo import AECEnv

from .gears import coordinate_inputs as coords
from .gears import turn_arrays as ta
from .gears.kinetic import OFFSETS
from .rl import DRIVE_CODES, Moves, _index, _space, _view, uniform
from .turn_duel import real, training_data

DESIGNER, TESTER = "designer", "tester"


def condition(size, action):
    """Decode one test index. An alternate speed exchanges the 18 and 54 ps pitch times."""
    if size not in (4, 36):
        raise ValueError("Expected 4 or 36 stresses")
    i = _index(action, size)
    if size == 4:
        return dict(case=ta.CASES[i])
    ds, dz, load, speed = OFFSETS[:, i]
    return dict(
        span_steps=int(ds), axial_angstrom=int(dz), overload=bool(load), alternate_speed=bool(speed)
    )


class StressTest(AECEnv):
    """Two steps per episode. Players see the sampled outcomes only after both actions."""

    metadata = {"name": "nanollm_stress_v1", "render_modes": [], "is_parallelizable": False}

    @classmethod
    def open(cls, folder, *, sha256, horizon="cycles", role="play", states=False):
        game, hidden = training_data(folder, sha256, horizon, role, states)
        return cls(game, hidden=hidden)

    @classmethod
    def from_machines(cls, folder, *, role="play"):
        from .gears.machine_turns import game

        return cls(game(folder, role=role))

    def __init__(self, game, *, hidden=None):
        if not isinstance(game, ta.Game):
            raise TypeError("Expected a placement game")
        if any(q.get("cohort") not in ("train", "play") for q in game.questions):
            raise ValueError("Use a fitting role for learning")
        if hidden is not None:
            if hidden.shape != (len(game), ta.WIDTH):
                raise ValueError("Different prompt count")
            ta.signature(hidden)
        self._game = game
        self._hidden = hidden
        self._rng = None
        self.possible_agents = [DESIGNER, TESTER]
        self.agents = []
        self.size = game.delivery.shape[-1]
        self._actions = {DESIGNER: Moves(ta.N), TESTER: Moves(self.size)}
        self._spaces = {}
        self._tests = np.arange(self.size, dtype=np.int16)[:, None]
        for agent in self.possible_agents:
            space = _space(int(self.action_space(agent).n), 1)
            space["request"] = real((len(coords.REQUEST_FEATURES),))
            if agent == DESIGNER:
                space["moves"] = real((ta.N, len(coords.MOVE_FEATURES)))
                if hidden is not None:
                    space["hidden"] = real((ta.WIDTH,))
            else:
                space["proposal"] = real((len(coords.MOVE_FEATURES),))
            self._spaces[agent] = space

    def action_space(self, agent):
        return self._actions[agent]

    def observation_space(self, agent):
        return self._spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None or self._rng is None:
            self._rng, entropy = seeding.np_random(seed)
            self._baseline = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(1,)))
        opts = options or {}
        n = len(self._game)
        i = _index(opts["index"], n) if "index" in opts else int(self._rng.integers(n))
        q = self._game.questions[i]
        brief = coords.parse(q["prompt"])
        if brief.mesh != q["mesh"]:
            raise ValueError("Mismatched prompt")
        self._index = i
        self._row = q
        self._brief = brief
        self._proposal = None
        self.agents = self.possible_agents.copy()
        self.agent_selection = DESIGNER
        self._skip_agent_selection = None
        self.terminations = dict.fromkeys(self.agents, False)
        self.truncations = dict.fromkeys(self.agents, False)
        self.rewards = dict.fromkeys(self.agents, 0.0)
        self._cumulative_rewards = self.rewards.copy()
        self.infos = {a: dict(request_id=q["id"]) for a in self.agents}

    def observe(self, agent):
        n = self.action_space(agent).n
        active = (
            agent in self.agents and not self.terminations[agent] and self.agent_selection == agent
        )
        mask = np.full(n, int(active), np.int8)
        menu = DRIVE_CODES if agent == DESIGNER else self._tests
        if not active:
            view = _view("", menu, mask, 0)
            for name in ("request", "moves", "proposal", "hidden"):
                if name in self._spaces[agent].spaces:
                    view[name] = np.zeros(self._spaces[agent][name].shape, np.float32)
            return view
        text = self._row["prompt"]
        if agent == TESTER:
            text += "\nProposed mounting " + ta.CODES[self._proposal] + ". Choose a test. "
            text += (
                "0 nominal, 1 near, 2 far, 3 reverse."
                if self.size == 4
                else "Return 12X+4Y+2L+T. X,Y=0,1,2 select -1,0,+1 steps in span and axial "
                "offset. L=0,1 selects nominal or overloaded torque. T=0,1 keeps or swaps pitch time."
            )
        view = _view(text, menu, mask, 1)
        view.update(request=self._brief.values.copy())
        moves = self._brief.moves(True)
        if agent == DESIGNER:
            view["moves"] = moves
            if self._hidden is not None:
                view["hidden"] = self._hidden[self._index].copy()
        else:
            view["proposal"] = moves[self._proposal].copy()
        return view

    def step(self, action):
        if not self.agents:
            raise RuntimeError("Reset the game before taking an action")
        agent = self.agent_selection
        if self.terminations[agent] or self.truncations[agent]:
            self._was_dead_step(action)
            return
        choice = _index(action, self.action_space(agent).n)
        self._cumulative_rewards[agent] = 0.0
        if agent == DESIGNER:
            self._proposal = choice
            self.agent_selection = TESTER
            self._clear_rewards()
            return
        ref = int(self._baseline.integers(self.size))
        key = (self._index, self._proposal)
        d = self._game.delivery[key]
        passed = self._game.passed[key]
        a, b = float(d[ref]), float(d[choice])
        self.rewards = {DESIGNER: (a + b) / 2, TESTER: a - b}
        self._accumulate_rewards()
        for player in self.agents:
            self.infos[player].update(
                code=ta.CODES[self._proposal],
                reference=ref,
                condition=choice,
                delivery=(a, b),
                passed=(bool(passed[ref]), bool(passed[choice])),
            )
            self.terminations[player] = True
        self.agent_selection = DESIGNER

    def close(self):
        self.agents = []


class Against(gym.Env):
    """Learn either role against a fixed opponent. Pass it an observation and a random generator."""

    metadata = {"render_modes": []}

    def __init__(self, game, *, role=DESIGNER, opponent=uniform):
        if (
            not isinstance(game, StressTest)
            or role not in game.possible_agents
            or not callable(opponent)
        ):
            raise ValueError("Expected a stress game, legal role and opponent")
        self.game = game
        self.role = role
        self.opponent = opponent
        self.action_space = game.action_space(role)
        self.observation_space = game.observation_space(role)
        self._live = False

    def _other(self):
        view = self.game.observe(self.game.agent_selection)
        self.game.step(self.opponent(view, self._rival))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._live = False
        if seed is not None or not hasattr(self, "_rival"):
            self._rival = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
        self.game.reset(seed=seed, options=options)
        if self.role == TESTER:
            self._other()
        self._live = True
        return self.game.observe(self.role), self.game.infos[self.role].copy()

    def step(self, action):
        if not self._live or self.game.agent_selection != self.role:
            raise RuntimeError("Reset the episode first")
        self.game.step(action)
        self._live = False
        if self.role == DESIGNER:
            self._other()
        end = self.game.observe(self.role)
        reward = self.game.rewards[self.role]
        info = self.game.infos[self.role].copy()
        while self.game.agents:
            self.game.step(None)
        return end, reward, True, False, info

    def close(self):
        self._live = False
        self.game.close()
