"""Run two-pitch placement experiments on demand. Never look up full-turn outcomes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from nanollm.posttrain.moving_arena import CENTER, grid_for

from . import coordinate_inputs as coords
from . import kinetic, moving, screen
from . import probe_game as pg
from . import turn_arrays as ta
from .surface import CLOCKS, Grid


def raw(brief, point, *, workers):
    """Study 9 installs at 2 loads and 2 speeds, in the order of the training arrays."""
    x, y, k = map(int, point)
    il = moving.LOADS.index(brief.load)
    it = moving.SPEEDS.index(brief.pitch)
    loads = moving.LOADS[il : il + 2]
    speeds = [brief.pitch, moving.SPEEDS[it ^ 1]]
    grid = Grid(grid_for(brief.mesh).mesh, CLOCKS[k])
    offsets = [tuple(map(int, v)) for v in kinetic.OFFSETS.T]
    locations = sorted({(u, v) for u, v, _, _ in offsets})

    def run(pair):
        dx, dy = pair
        return list(moving.play_location(grid, x + dx, y + dy, loads=loads, speeds=speeds))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        trials = dict(zip(locations, pool.map(run, locations), strict=True))
    rows = []
    for dx, dy, dl, dt in offsets:
        row = trials[dx, dy][dl * 2 + dt]
        if (row["span_id"], row["axial_id"], row["clock"], row["load_pn_nm"], row["pitch_ps"]) != (
            x + dx,
            y + dy,
            CLOCKS[k],
            loads[dl],
            speeds[dt],
        ):
            raise ValueError("Short run changed position, load or order")
        rows.append(row)
    data = {
        col: np.array([np.nan if r.get(col) is None else r[col] for r in rows], dtype=float)
        for col in moving.METRICS
    }
    data["state"] = np.array([kinetic.STATES.index(r["status"]) for r in rows])
    data["completion"] = np.array(
        [r["steps"] / round(moving.PITCHES * r["pitch_ps"] / moving.DT) for r in rows]
    )
    return data


@dataclass(frozen=True)
class Reading:
    passed: np.ndarray
    delivery: np.ndarray
    league: float
    features: dict

    @property
    def signal(self):
        return np.r_[
            self.passed, self.delivery, self.league, self.passed.mean(), self.delivery.mean()
        ].astype(np.float32)

    def record(self):
        return dict(
            passed=self.passed.tolist(),
            delivery=self.delivery.tolist(),
            league=self.league,
            summary=self.features,
        )


class Bench:
    """Cache exact repeats of a move. Each player still pays the same query budget."""

    def __init__(self, brief, *, workers=1):
        self.brief = brief
        self.mesh = brief.mesh
        self.workers = workers
        self._cache = {}

    def stress(self, points, load, pitch):
        if load != self.brief.load or pitch != self.brief.pitch:
            raise ValueError("Wrong operating conditions")
        trials = []
        for pt in points:
            key = tuple(map(int, pt))
            if key not in self._cache:
                self._cache[key] = raw(self.brief, key, workers=self.workers)
            trials.append(self._cache[key])
        return {k: np.stack([g[k] for g in trials]) for k in trials[0]}

    def __len__(self):
        return len(self._cache)

    def measure(self, code):
        b = self.brief
        point = b.point(code)
        observations = self.stress([point], b.load, b.pitch)
        score, passed, _ = kinetic.assess(observations, b.support, b.goal)
        delivery = np.where(passed, observations["delivery_fraction"], 0)[0]
        league = float(0.25 * score[0, CENTER] + 0.25 * score.mean() + 0.50 * score.min())
        features = screen.measurements(b, [code], self)[code]
        if not np.allclose(
            [features["league"], features["all_delivered"], features["all_passed"]],
            [league, delivery.mean(), passed.mean()],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Different short measurements")
        return Reading(passed[0], delivery, league, features)


def shortlist(bench, codes, selector):
    """One committed choice from an ordered list of five distinct tests."""
    if len(set(codes)) != pg.CALLS or len(codes) != pg.CALLS or not set(codes) <= set(ta.CODES):
        raise ValueError("Need five distinct legal moves")
    measured = {code: bench.measure(code) for code in codes}
    if selector in ("mean", "league"):

        def value(c):
            x = measured[c]
            return round(float(x.delivery.mean()) if selector == "mean" else x.league, 10)

        choice = max(codes, key=value)
    elif hasattr(selector, "choose_screen"):
        choice = selector.choose_screen(codes, {k: x.features for k, x in measured.items()}).code
    else:
        raise ValueError("Unknown short selector")
    return choice, {code: r.record() for code, r in measured.items()}


def probe(bench, prompt, agent, *, fixed=False):
    """Invoke exactly one fresh short reading after each decision. Never reveal the cache."""
    state = agent.start(*coords.batch([prompt], True))
    readings = {}
    opening = None
    for i in range(pg.CALLS):
        if fixed:
            if opening is None:
                opening = np.argsort(-state.query()[0].round(8), kind="stable")
            index = opening[i]
        else:
            index = state.query()[0].round(8).argmax()
        code = ta.CODES[index]
        result = bench.measure(code)
        if code in readings:
            raise ValueError("Duplicate move")
        readings[code] = result.record()
        state.add(np.array([index]), result.signal[None])
    slot = state.keep()[0].round(8).argmax()
    return tuple(readings)[slot], readings
