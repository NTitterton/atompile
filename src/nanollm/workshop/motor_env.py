"""One installation and four simultaneous replies under the Motor League training protocol."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from nanollm.rival import bench, features, game, policy, program
from nanollm.rival.duel import InstallationDuel
from nanollm.rival.env import RepairEnv

from . import motor_game as motor

SENSORS = 24


def view(build, installation, results):
    """Use the existing 22 readings followed by two speed errors per launch."""
    signals = []
    for row, case in zip(motor.project(results), installation.trials(), strict=True):
        # A stopped input can leave the ratio undefined.
        sensor = dict(row)
        if sensor.get("ratio_fraction") is None:
            sensor["ratio_fraction"] = 1.0
        values = features.observation(sensor, case)
        for key, tolerance in (("throughput", 0.20), ("late_throughput", 0.10)):
            speed = row.get(key)
            values.append(-3.0 if speed is None else np.clip((speed - 1.0) / tolerance, -3.0, 3.0))
        signals.append(values)
    return dict(
        design=np.asarray(features.design(build.program), np.float32),
        launches=np.asarray(signals, np.float32),
    )


def outcome(parent, installation, original, moves, builds, groups):
    """One lane of contest.slot_rewards, including its tie break and critic baseline."""
    if not len(moves) == len(builds) == len(groups) == motor.settings()["search"]["children"]:
        raise ValueError("Expected all four replies")
    summary = [game.report(motor.project(r)) for r in [original, *groups]]
    rewards = [s["training"] for s in summary]
    selected = int(np.argmax(rewards))
    pay = policy.tensor([rewards[1:]])
    label = motor.diagnosis(original)
    all_builds = [parent, *builds]
    return dict(
        machine=parent.program,
        installation=installation.vector,
        codes=[str(m) for m in moves],
        diagnosis=label,
        correct=[m.fault == label for m in moves],
        builds=[b.program for b in all_builds],
        summary=summary,
        choice=selected,
        retained=all_builds[selected].program,
        rewards=rewards[1:],
        advantage=policy.advantages(pay)[0].tolist(),
        payoff=float(pay.mean()),
        next_request=bench.brief(all_builds[selected], installation),
    )


class MotorRound(gym.Env):
    """A single decision with four parallel edits from one measured parent.

    The scalar reward is the mean training reward across the four replies. The
    scores of all five designs, the per-reply advantages, and the physical grades are in info.
    Use a checkout with the training and RL extras and compiled geometry kernels.
    """

    metadata = {"render_modes": []}

    def __init__(self, *, workers=2):
        if type(workers) is not int or workers not in range(1, 5):
            raise ValueError("Use one to four CPU workers")
        self._pool = None
        self._opening = None
        self.workers = workers
        self.width = motor.settings()["search"]["children"]
        self.action_space = spaces.MultiDiscrete(
            np.tile([len(v) for v in program.domains()], (self.width, 1))
        )
        self.observation_space = spaces.Dict(
            {
                "design": spaces.Box(-3.0, 3.0, shape=(42,), dtype=np.float32),
                "launches": spaces.Box(-3.0, 3.0, shape=(4, SENSORS), dtype=np.float32),
            }
        )

    def encode(self, codes):
        if isinstance(codes, str) or len(codes) != self.width:
            raise ValueError("Expected four 18-digit codes")
        return np.stack([RepairEnv.encode(s) for s in codes])

    def decode(self, action):
        table = np.asarray(action)
        if table.dtype.kind not in "iu" or not self.action_space.contains(table):
            raise ValueError("Expected four legal six-field actions")
        return [str(program.Edit.from_tokens(row[0], row[1:])) for row in table.tolist()]

    def _launch(self, builds, installation):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.workers)
        tasks = [installation] * len(builds)
        mode = motor.mode("search")
        runs = motor.measure(self._pool, builds, tasks, mode)
        return motor.verify(runs, builds, tasks, mode, contacts=True)

    def _observe(self, b, s, r):
        state = view(b, s, r)
        if not self.observation_space.contains(state):
            raise ValueError("Invalid motor observations")
        return state

    def begin(self, build, installation):
        self._opening = None
        (results,) = self._launch([build], installation)
        prompt = motor.describe(build, installation, results)
        state = self._observe(build, installation, results)
        self._opening = (build, installation, results)
        return state, dict(
            prompt=prompt,
            machine=build.program,
            installation=installation.vector,
            readings=copy.deepcopy(results),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and (not isinstance(options, dict) or set(options) - {"request"}):
            raise ValueError("Use a physical request or sample a new installation")
        if options:
            return self.begin(*bench.request(options["request"]))
        starts = game.openings()
        b = starts[int(self.np_random.integers(len(starts)))]
        s = game.draw(int(self.np_random.integers(2**32)), count=1)[0]
        return self.begin(b, s)

    def step(self, action):
        if self._opening is None:
            raise gym.error.ResetNeeded("Reset before submitting four replies")
        parent, installation, raw = self._opening
        moves = [program.Edit.parse(v) for v in self.decode(action)]
        choices = [m.apply(parent) for m in moves]
        replies = self._launch(choices, installation)
        info = outcome(parent, installation, raw, moves, choices, replies)
        k = info["choice"]
        state = self._observe([parent, *choices][k], installation, [raw, *replies][k])
        info["readings"] = replies
        self._opening = None
        return state, info["payoff"], True, False, info

    def close(self):
        self._opening = None
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


class MotorDuel(InstallationDuel):
    """A tester picks an installation, then a designer commits all four replies."""

    metadata = {
        "name": "nanollm_motor_duel_v1",
        "render_modes": ["ansi"],
        "is_parallelizable": False,
    }

    arena = MotorRound

    def __init__(self, *, workers=2, render_mode=None):
        super().__init__(self.arena(workers=workers), 42 + 4 * SENSORS, render_mode=render_mode)

    def draw(self, rng, options):
        parent = options.get("parent")
        if parent is not None and "opening" in options:
            raise ValueError("Choose a parent or an opening index")
        if "round" in options or "lane" in options:
            cfg = motor.settings()["search"]
            step, lane = (options.get(k) for k in ("round", "lane"))
            if (
                type(step) is not int
                or type(lane) is not int
                or step not in range(cfg["rounds"])
                or lane not in range(cfg["lanes"])
                or "opening" in options
            ):
                raise ValueError("Specify a training round and lane without an opening override")
            if step == 0:
                start = game.openings()[lane % len(game.openings())]
                if parent is not None and game.Build(*parent) != start:
                    raise ValueError("Different first-round parent")
            else:
                if parent is None:
                    raise ValueError("Supply the parent retained in the preceding round")
                start = game.Build(*parent)
            offers = game.draw(cfg["seed"], 0, step, lane, count=self.count)
            return start, offers, dict(round=step, lane=lane, parent=start.program)
        if parent is not None:
            start = game.Build(*parent)
            offers = game.draw(int(rng.integers(2**32)), count=self.count)
            return start, offers, dict(parent=start.program)
        return super().draw(rng, options)

    @staticmethod
    def vector(state):
        return np.concatenate([state["design"], state["launches"].ravel()])

    @staticmethod
    def payoff(info):
        return info["payoff"]

    @staticmethod
    def summary(info):
        return f"Retained {info['retained']}, mean reply reward {info['payoff']:.5f}"
