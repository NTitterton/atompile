"""Load warm-start outcomes and evaluate coupled load and placement errors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from nanollm.mechanics import EV_TO_PN_NM

from .bank import split_for
from .moving import DT, LOADS, METRICS, OUT, PER_SPAN, PITCHES, SPEEDS
from .parts import Mesh
from .surface import AXIAL, CLOCKS, Grid

SHAPE = (len(CLOCKS), 25, len(AXIAL), len(LOADS), len(SPEEDS))
STATES = ("completed", "slipped", "collision", "unseated", "blocked", "unresolved")
KEYS = (
    "split",
    "mesh",
    "clock",
    "span_id",
    "axial_id",
    "span_angstrom",
    "axial_angstrom",
    "load_pn_nm",
    "pitch_ps",
    "dt_ps",
    "requested_pitches",
    "cold_start",
    "sigma_multiplier",
    "status",
    "steps",
)
GOALS = ("delivery", "tracking", "reaction")
WEIGHTS = np.asarray([[0.7, 0.15, 0.15], [0.15, 0.7, 0.15], [0.15, 0.15, 0.7]])
# The two higher load levels are overload tests of 360 and 810 pN nm.
DUTY = tuple(x for x in LOADS if abs(x) < 1820)
OFFSETS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [0, 1], [0, 1], indexing="ij")).reshape(
    4, -1
)


def axis(values, allowed):
    result = np.full(values.shape, -1, dtype=np.int32)
    for i, option in enumerate(allowed):
        result[values == option] = i
    if (result < 0).any():
        raise ValueError("Out-of-grid value in a motion table")
    return result


@dataclass(frozen=True)
class Motions:
    mesh: str
    values: dict[str, np.ndarray]

    @classmethod
    def read(cls, mesh: str, root: Path = OUT):
        grid = Grid(Mesh.parse(mesh), 0)
        files = [root / split_for(mesh) / f"{mesh}-k{k}.parquet" for k in CLOCKS]
        for path in files:
            if pq.ParquetFile(path).metadata.num_rows != len(grid.span) * PER_SPAN:
                raise ValueError("Short trajectory table")
        t = pq.read_table(files, columns=list(KEYS + METRICS))
        data = {key: t[key].to_numpy() for key in t.column_names}
        for key, fixed in (
            ("mesh", mesh),
            ("split", split_for(mesh)),
            ("dt_ps", DT),
            ("requested_pitches", PITCHES),
            ("cold_start", False),
            ("sigma_multiplier", 1.0),
        ):
            if not (data[key] == fixed).all():
                raise ValueError(f"Changed dynamics parameter {key}")
        index = (
            axis(data["clock"], CLOCKS),
            data["span_id"],
            data["axial_id"],
            axis(data["load_pn_nm"], LOADS),
            axis(data["pitch_ps"], SPEEDS),
        )
        ids = np.ravel_multi_index(index, SHAPE)
        if not np.array_equal(np.sort(ids), np.arange(np.prod(SHAPE))):
            raise ValueError("Missing or repeated trajectory")
        if not np.array_equal(data["span_angstrom"], grid.span[index[1]]) or not np.array_equal(
            data["axial_angstrom"], AXIAL[index[2]]
        ):
            raise ValueError("Wrong physical placement")
        status = axis(data["status"], STATES)
        full = status == 0
        tracked = status <= 2
        steps = data["steps"]
        expected = np.rint(PITCHES * data["pitch_ps"] / DT).astype(int)
        if (
            (steps[full] != expected[full]).any()
            or (steps[~tracked] != 0).any()
            or not np.allclose(steps[tracked] * DT, data["elapsed_ps"][tracked])
            or (steps > expected).any()
            or (steps < 0).any()
        ):
            raise ValueError("Inconsistent trajectory duration")
        for key in METRICS:
            if key == "delivery_fraction":
                continue
            if not np.array_equal(tracked, np.isfinite(data[key])):
                raise ValueError(f"Missing or spurious field {key}")
        balance = data["net_work_ev"] - data["load_work_ev"] - data["delta_energy_ev"]
        known = data["positive_work_ev"] + np.maximum(-data["delta_energy_ev"], 0)
        if not np.allclose(balance[tracked], data["energy_error_ev"][tracked]):
            raise ValueError("Inconsistent work balance")
        fraction = data["delivery_fraction"]
        valid = full & (known > 1e-10) & (data["energy_error_fraction"] < 0.02)
        if not np.array_equal(np.isfinite(fraction), valid) or not np.allclose(
            fraction[valid], data["load_work_ev"][valid] / known[valid]
        ):
            raise ValueError("Inconsistent work fraction")
        order = np.argsort(ids)
        items = {col: data[col][order].reshape(SHAPE) for col in METRICS + ("steps",)}
        items["state"] = status[order].reshape(SHAPE)
        items["completion"] = (steps / expected)[order].reshape(SHAPE)
        return cls(mesh, items)

    def at(self, placement):
        return {key: array[placement] for key, array in self.values.items()}

    def nominal(self, point, load, pitch):
        x, y, k = point
        return self.at((k, x, y, LOADS.index(load), SPEEDS.index(pitch)))

    def stress(self, points, load, pitch):
        if load not in DUTY:
            raise ValueError("No overload case on the grid")
        x, y, k = np.asarray(points).T[:, :, None]
        if (
            x.min() < 1
            or x.max() > SHAPE[1] - 2
            or y.min() < 1
            or y.max() > SHAPE[2] - 2
            or k.min() < 0
            or k.max() >= len(CLOCKS)
        ):
            raise ValueError("Stress probes outside the moving grid")
        dx, dy, dl, dt = OFFSETS
        return self.at((k, x + dx, y + dy, LOADS.index(load) + dl, SPEEDS.index(pitch) ^ dt))


def assess(data, support, goal):
    """Return a constrained short-run score, feasibility and separate audit flags."""
    if not 0 < support < 500 or goal not in GOALS:
        raise ValueError("Invalid test specification")
    finished = data["state"] == 0
    balance = data["energy_error_fraction"]
    delivery = data["delivery_fraction"]
    accurate = (
        finished
        & np.isfinite(delivery)
        & (balance <= 0.005)
        & (delivery >= 0)
        & (delivery <= 1 + 2 * balance + 1e-8)
    )
    # clip only for the objective. Never inflate a high reward with integrator drift.
    useful = np.clip(np.nan_to_num(delivery), 0, 1)
    ratio_error = np.abs(1 - np.nan_to_num(data["ratio_fraction"]))
    phase = np.nan_to_num(data["peak_phase_teeth"], nan=0.5)
    scatter = np.nan_to_num(data["phase_std_teeth"], nan=0.5)
    force = np.nan_to_num(data["peak_reaction_nn"], nan=10 * support)
    gap = np.nan_to_num(data["min_r_over_sigma"], nan=0.0)
    violation = (
        np.maximum(0.0, 0.68 - gap) / 0.05
        + np.maximum(0.0, force / support - 1)
        + np.maximum(0.0, ratio_error / 0.05 - 1)
        + np.maximum(0.0, phase / 0.3 - 1)
    )
    ok = accurate & (violation <= 0)
    tracked = np.exp(-(ratio_error / 0.03 + scatter / 0.06 + phase / 0.4))
    margin = 1 / (1 + force / support)
    quality = np.einsum(
        "i,i...->...", WEIGHTS[GOALS.index(goal)], np.stack((useful, tracked, margin))
    )
    score = np.where(ok, quality, -0.05 - 0.6 * np.tanh(violation) - 0.1 * (1 - quality))
    # An aborted run can never earn credit from a high instantaneous load
    # response. Keep numerical rejections distinct from physical slip.
    # Prefer a later failure if every candidate fails. Even a last-step
    # failure remains below a completed but inadmissible trajectory.
    failure = -1.0 + 0.17 * data["completion"]
    score = np.where(accurate, score, np.where(finished, -0.8, failure))
    return score, ok, accurate


def summarize(motions: Motions):
    data = motions.values
    count = data["state"].size
    status = {name: int((data["state"] == i).sum()) for i, name in enumerate(STATES)}
    mask = data["state"] == 0
    _, _, accurate = assess(data, 10, "delivery")
    result = {
        "rows": count,
        "steps": int(data["steps"].sum()),
        "status": status,
        "work_checks_passed": int(accurate.sum()),
        "delivery_above_one": int((data["delivery_fraction"] > 1).sum()),
        "quantiles": [0, 0.1, 0.5, 0.9, 0.99, 1],
    }
    for key in (
        "ratio_fraction",
        "min_r_over_sigma",
        "peak_reaction_nn",
        "peak_phase_teeth",
        "energy_error_fraction",
        "delivery_fraction",
    ):
        sample = data[key][mask & np.isfinite(data[key])]
        result[key] = np.quantile(sample, result["quantiles"]).tolist() if len(sample) else []
    return result


def nominal_input_work(load, follower_teeth):
    """Ideal output work per pitch at the requested constant speed and signed torque."""
    return abs(load) * (2 * np.pi / follower_teeth) / EV_TO_PN_NM
