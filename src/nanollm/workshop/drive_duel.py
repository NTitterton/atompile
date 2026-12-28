"""Simultaneous, zero-sum installation challenges for one machine with two drives.

DriveDuel reads just the Two Drives training tables. LiveDriveDuel uses new
machines and installations with the checkout's native CPU kernels. Both sides
see the entire menu, with no simulator readings or hint of the other's choice.
"""

from __future__ import annotations

import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from atompile import drive_choices as choices

DESIGNER, TESTER = "designer_0", "tester_0"
WIDTH = {DESIGNER: 6, TESTER: 8}
# The saved requests store load before pitch. The prompt describes pitch first.
AXES = ("start", "span", "axial", "load", "pitch", "diameter")


@dataclass(frozen=True)
class _Menu:
    prompt: str
    hold: str
    sites: tuple[dict, ...]
    codes: tuple[str, ...]
    readings: dict | None

    @property
    def id(self):
        return hashlib.sha256(self.prompt.encode()).hexdigest()

    def request(self, i, j, cfg):
        site = self.sites[j]
        start, span, axial, pitch, load, scale = choices.condition(site, cfg)
        return dict(
            machine=json.loads(self.codes[i]),
            normalized=[site[k] for k in AXES],
            installation=dict(
                start=start,
                span_error_angstrom=span,
                axial_error_angstrom=axial,
                load_pn_nm=load,
                pitch_ps=pitch,
                sigma_multiplier=scale,
            ),
        )


def _observations(menu, cfg):
    """The first bit of each row marks a real entry. No option repeats for padding."""
    machines = np.zeros((WIDTH[DESIGNER], 25), np.float32)
    sites = np.zeros((WIDTH[TESTER], 7), np.float32)
    for i, code in enumerate(menu.codes):
        row = json.loads(code)
        cuts = [(row[k] >> n) & 1 for k in choices.FIELDS[:2] for n in range(10)]
        position = []
        for k in ("span", "axial"):
            lo, hi = cfg["design"][k]
            position.append(2 * (row[k] - lo) / (hi - lo) - 1)
        register = row["clock"] / (cfg["design"]["clock"] - 1)
        machines[i] = [1, code == menu.hold, *cuts, *position, register]
    for j, site in enumerate(menu.sites):
        start = site["start"] / (cfg["tolerance"]["start_teeth"] - 1)
        sites[j] = [1, start, *(site[k] for k in AXES[1:])]
    return {
        agent: dict(
            machines=machines.copy(),
            installations=sites.copy(),
            action_mask=table[:, 0].astype(np.int8),
        )
        for agent, table in ((DESIGNER, machines), (TESTER, sites))
    }


def _action(action, limit):
    if (
        isinstance(action, bool)
        or not isinstance(action, (int, np.integer))
        or not 0 <= int(action) < limit
    ):
        raise ValueError("Expected one unmasked index per player")
    return int(action)


class _Duel(ParallelEnv):
    """The players choose simultaneously and receive opposite rewards after eight starts."""

    metadata = {"name": "nanollm_two_drives_v1", "render_modes": [], "is_parallelizable": True}

    def __init__(self, cfg):
        self._cfg = cfg
        self._rng = np.random.default_rng()
        self.possible_agents = [DESIGNER, TESTER]
        self.agents = []
        self._menu = None
        self._actions = {a: spaces.Discrete(width) for a, width in WIDTH.items()}
        self._spaces = {
            a: spaces.Dict(
                machines=spaces.Box(-1, 1, (WIDTH[DESIGNER], 25), np.float32),
                installations=spaces.Box(-1, 1, (WIDTH[TESTER], 7), np.float32),
                action_mask=spaces.MultiBinary(width),
            )
            for a, width in WIDTH.items()
        }

    def action_space(self, agent):
        return self._actions[agent]

    def observation_space(self, agent):
        return self._spaces[agent]

    def reset(self, seed=None, options=None):
        self._menu = None
        self.agents = []
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Parallel wrappers may set additional unused options.
        opts = {} if options is None else options
        if not isinstance(opts, dict) or "split" in opts:
            raise ValueError("No split selection. Archived duels use only training data")
        menu = self._draw(opts)
        obs = _observations(menu, self._cfg)
        self._menu = menu
        self.agents = list(self.possible_agents)
        common = dict(
            id=menu.id,
            machines=menu.codes,
            current=menu.codes.index(menu.hold),
            # Preserve full precision when handing the menu to the model or the replay tool.
            installations=tuple(tuple(site[k] for k in AXES) for site in menu.sites),
        )
        # The label export prompt describes a uniform mean. A tester here can shift that mean.
        return obs, {DESIGNER: dict(**common, prompt=menu.prompt), TESTER: common}

    def step(self, actions):
        menu = self._menu
        if menu is None:
            raise RuntimeError("Reset before playing a two-drive challenge")
        if not isinstance(actions, dict) or actions.keys() != WIDTH.keys():
            raise ValueError("Commit both choices together")
        i = _action(actions[DESIGNER], len(menu.codes))
        j = _action(actions[TESTER], len(menu.sites))
        speed, torque, units = self._read(menu, i, j)
        passed = speed + torque
        if units != passed + 8 * (passed == 8):
            raise ValueError("Inconsistent joint reward")
        score = units / 16
        result = dict(
            id=menu.id,
            request=menu.request(i, j, self._cfg),
            design_index=i,
            site_index=j,
            speed_passed=speed,
            torque_passed=torque,
            score=score,
        )
        obs = _observations(menu, self._cfg)
        for view in obs.values():
            view["action_mask"].fill(0)
        rewards = {DESIGNER: score, TESTER: -score}
        done, truncated = dict.fromkeys(self.agents, True), dict.fromkeys(self.agents, False)
        self.agents = []
        self._menu = None
        return obs, rewards, done, truncated, {DESIGNER: result, TESTER: copy.deepcopy(result)}

    def close(self):
        self.agents = []
        self._menu = None


class DriveDuel(_Duel):
    """Replay the exact choices available in the train split, including tied menus."""

    def __init__(self, source=Path("artifacts/tables/two-drives"), *, sha256=None):
        db, cfg, _ = choices.training(source, sha256)
        super().__init__(cfg)
        self._menus = {}
        for prompt, row in choices.examples(db, cfg):
            menu = _Menu(
                prompt,
                row["hold"],
                tuple(row["installations"].values()),
                tuple(choices.ordered(row["starts"])),
                row["starts"],
            )
            if menu.id != row["id"] or menu.id in self._menus:
                raise ValueError("Inconsistent training prompt identity")
            self._menus[menu.id] = menu
        self.ids = tuple(sorted(self._menus))

    def _draw(self, opts):
        if "id" in opts:
            key = opts["id"]
            if not isinstance(key, str) or key not in self._menus:
                raise ValueError("Unknown training prompt")
        else:
            key = self.ids[int(self._rng.integers(len(self.ids)))]
        return self._menus[key]

    @staticmethod
    def _read(menu, i, j):
        return menu.readings[menu.codes[i]][j]


class LiveDriveDuel(_Duel):
    """Use a caller's two to six machines and redraw the installations each episode.

    Use a checkout with built native kernels. The first machine is the incumbent.
    The move order follows the prompt. Only the selected cell runs the simulator.
    """

    def __init__(self, machines, *, sites=4, workers=1):
        from nanollm.rival import game
        from nanollm.workshop import tooth_rows as rows

        if type(workers) is not int or workers not in range(1, 5):
            raise ValueError("Choose one to four CPU workers")
        if type(sites) is not int or sites not in (4, 8):
            raise ValueError("Choose four or eight installations")
        if not isinstance(machines, (list, tuple)) or not 2 <= len(machines) <= WIDTH[DESIGNER]:
            raise ValueError("Use two to six machines")
        super().__init__(game.settings())
        self._builds = {}
        for spec in machines:
            if not isinstance(spec, dict) or spec.keys() != set(choices.FIELDS):
                raise ValueError("Expected the machine from a two-drive request")
            build = rows.Design(*(spec[k] for k in choices.FIELDS))
            code = choices.compact(dict(zip(choices.FIELDS, build.vector, strict=True)))
            if build in self._builds.values():
                raise ValueError("Choose distinct machines")
            self._builds[code] = build
        self._count = sites
        self._pool = ThreadPoolExecutor(max_workers=workers)

    def _draw(self, opts):
        from nanollm.rival import game

        if "id" in opts or self._pool is None:
            raise ValueError("Use an open live environment and a seed for fresh installations")
        seed = int(self._rng.integers(2**32))
        sites = tuple(asdict(s) for s in game.draw(seed, count=self._count))
        settings = [choices.condition(site, self._cfg) for site in sites]
        hold = next(iter(self._builds))
        codes = tuple(choices.ordered(self._builds))
        return _Menu(choices.prompt(hold, codes, settings), hold, sites, codes, None)

    def _read(self, menu, i, j):
        from nanollm.rival import game, session
        from nanollm.workshop import tooth_rows as rows

        design = self._builds[menu.codes[i]]
        site = game.Installation(**menu.sites[j])
        pair = rows.evaluate(self._pool, design, site, session.MODE)
        passes = [sum(r["admissible"] for r in pair[key]) for key in rows.DRIVES]
        return *passes, int(16 * rows.score(pair)[0])

    def close(self):
        super().close()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
