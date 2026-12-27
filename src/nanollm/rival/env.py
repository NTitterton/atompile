"""Gymnasium access to the four-launch, two-attempt repair task."""

from __future__ import annotations

from contextlib import ExitStack

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import bench, features, game, program, session


class RepairEnv(gym.Env):
    """The agent sees the latest proposal and has two attempts to beat the opening.

    The return is the gain in the best grade at fixed installation and resolution.
    The simulator never promotes a machine between attempts. No action is invalid
    when the design hits a limit. The same clipping rule as training applies.
    """

    metadata = {"render_modes": []}

    def __init__(self, *, workers=2):
        session.configure()
        if type(workers) is not int or workers not in range(1, 5):
            raise ValueError("Choose from one to four workers")
        self.workers = workers
        self.action_space = spaces.MultiDiscrete([len(axis) for axis in program.domains()])
        self.observation_space = spaces.Dict(
            {
                "design": spaces.Box(-3.0, 3.0, shape=(42,), dtype=np.float32),
                "launches": spaces.Box(-3, 3, shape=(4, 22), dtype=np.float32),
                "attempts": spaces.Discrete(session.LIMIT + 1),
                "best": spaces.Box(0, 2.0, shape=(1,), dtype=np.float32),
            }
        )
        self._stack = ExitStack()
        self._simulate = None
        self._history = None

    def _measure(self, build, stress, mode):
        if self._simulate is None:
            self._simulate = self._stack.enter_context(bench.simulator(self.workers))
        return self._simulate(build, stress, mode)

    @staticmethod
    def encode(code):
        edit = program.Edit.parse(code)
        return np.array([edit.fault, *edit.indices()], dtype=np.int64)

    def decode(self, action):
        values = np.asarray(action)
        if values.dtype.kind not in "iu" or not self.action_space.contains(values):
            raise ValueError("Expected six integer action indices")
        diagnosis, *indices = values.tolist()
        return str(program.Edit.from_tokens(diagnosis, indices))

    def _observe(self):
        h = self._history
        build, records = h.current
        state = dict(
            design=np.asarray(features.design(build.program), np.float32),
            launches=np.asarray(features.readings(records, h.installation.trials()), np.float32),
            attempts=h.attempts,
            best=np.asarray([game.grade(h.best[1])], np.float32),
        )
        if not self.observation_space.contains(state):
            raise ValueError("Invalid simulated observation")
        info = dict(
            machine=build.program,
            installation=h.installation.vector,
            choice=h.choice,
            summary=game.report(records),
            prompt=None if h.finished else h.observation(),
        )
        if h.finished:
            info["session"] = h.record()
        return state, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and (not isinstance(options, dict) or set(options) - {"request"}):
            raise ValueError("Only a physical request may override the sampled episode")
        if options and "request" in options:
            build, stress = bench.request(options["request"])
        else:
            openings = game.openings()
            build = openings[int(self.np_random.integers(len(openings)))]
            stress = game.draw(int(self.np_random.integers(2**32)), count=1)[0]
        return self.begin(build, stress)

    def begin(self, build, stress):
        """Measure an explicit pair from an opponent, using its original installation."""
        self._history = session.Session(stress, build, self._measure(build, stress, session.MODE))
        return self._observe()

    def step(self, action):
        h = self._history
        if h is None or h.finished:
            raise gym.error.ResetNeeded("Call reset to start a new repair")
        code = self.decode(action)
        fault = program.diagnosis(h.current[1])
        previous = game.grade(h.best[1])
        h.append(code, simulate=self._measure)
        observation, info = self._observe()
        info.update(code=code, diagnosis_correct=program.Edit.parse(code).fault == fault)
        reward = game.grade(h.best[1]) - previous
        return observation, reward, h.finished, False, info

    def close(self):
        self._history = None
        self._simulate = None
        self._stack.close()
