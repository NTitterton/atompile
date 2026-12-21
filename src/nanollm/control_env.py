"""A Gymnasium speed-control task with a fresh atom-contact integration per action."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .transmission import controller


class GovernorEnv(gym.Env):
    """Observe signed speed fractions and choose the torque gain for the next 1 ps."""

    metadata = {"render_modes": []}

    def __init__(self, bench, *, max_actions=4800, **conditions):
        if (
            not isinstance(bench, controller.Bench)
            or type(max_actions) is not int
            or not 1 <= max_actions <= 4800
        ):
            raise ValueError("Use a Governor bench and a budget from 1 to 4800 readings")
        self.bench = bench
        self._pool = {q["id"]: q for q in bench.requests(**conditions)}
        if not self._pool:
            raise ValueError("No launches meet those initial conditions")
        self._keys = tuple(self._pool)
        self._limit = max_actions
        self._motor = None
        self._over = True
        self.action_space = spaces.Box(0.0, 1.5, shape=(1,), dtype=np.float64)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float64)

    @classmethod
    def open(cls, folder, *, sha256, **kwargs):
        return cls(controller.Bench(folder, sha256=sha256), **kwargs)

    def _observe(self, obs):
        return np.array([obs["driver_rad_ps"], obs["follower_rad_ps"]], np.float64) / self._target

    def reset(self, *, seed=None, options=None):
        if options is not None and (not isinstance(options, dict) or set(options) - {"id"}):
            raise ValueError("Optional reset argument is a launch id")
        key = (options or {}).get("id")
        if key is not None and (not isinstance(key, str) or key not in self._pool):
            raise ValueError("Launch does not belong to this environment")
        super().reset(seed=seed)
        if key is None:
            key = self._keys[int(self.np_random.integers(len(self._keys)))]
        self.close()
        q = self._pool[key]
        rate = q["target_driver_rad_ps"]
        self._target = np.array([rate, -rate * q["ratio"]])
        self._motor = self.bench.launch(key)
        self._over = False
        self._readings = 0
        self._key = key
        return self._observe(self._motor.observation), {"id": key, "time_ps": 0.0}

    def step(self, action):
        if self._motor is None or self._over:
            raise gym.error.ResetNeeded("Call reset before taking an action")
        a = np.asarray(action)
        if a.shape != (1,) or a.dtype.kind not in "iuf":
            raise ValueError("Use a one-element numeric action")
        obs = self._motor.step(a[0])
        self._readings += 1
        terminated = self._motor.done
        truncated = not terminated and self._readings == self._limit
        self._over = terminated or truncated
        info = {"id": self._key, "time_ps": obs["time_ps"]}
        reward = 0.0
        if terminated:
            result = self._motor.result
            info["result"] = result
            if result["admissible"]:
                reward = float(result["delivery_fraction"])
        return self._observe(obs), reward, terminated, truncated, info

    def close(self):
        if self._motor is not None:
            self._motor.close()
            self._motor = None
        self._over = True
