"""Read observations and outcomes of one flexible bevel drive without reading atomic frames."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    """Input-end speeds at decision time, relative to the signed target."""

    time_ps: float
    instant: float
    average: float

    def command(self, sensor: str, *, gain: float, bias: float, limit: float) -> float:
        """Use one sensor on this recorded history. The result is a torque ratio."""
        if (
            sensor not in ("instant", "average")
            or not all(
                math.isfinite(x)
                for x in (self.time_ps, self.average, self.instant, gain, bias, limit)
            )
            or limit <= 0
        ):
            raise ValueError("Invalid speed, controller or torque limit")
        speed = self.average if sensor == "average" else self.instant
        return min(limit, max(0.0, bias + gain * (1.0 - speed)))


@dataclass(frozen=True)
class Outcome:
    """Motion during the next interval, unavailable when choosing this command."""

    drive: float
    output: float
    drive_rim: float
    output_rim: float
    peak_nn: float
    positive_ev: float
    input_ev: float
    load_ev: float


@dataclass(frozen=True)
class Decision:
    reading: Reading
    command: float
    outcome: Outcome


@dataclass(frozen=True)
class Trajectory:
    name: str
    method: str
    load_pn_nm: float
    step_fs: float
    gain: float
    bias: float
    limit: float
    decisions: tuple[Decision, ...]

    def command(self, reading: Reading, *, sensor=None) -> float:
        return reading.command(
            self.method if sensor is None else sensor,
            gain=self.gain,
            bias=self.bias,
            limit=self.limit,
        )


def decode(run, intervals):
    """Recover each decision from its input readings and the preceding recorded turn."""
    rows = list(intervals)
    count, steps, dt = run["intervals"], 2 * run["steps_per_block"], run["interval_ps"]
    key = run["run"]
    params = {k: run[k] for k in ("gain", "bias", "limit")}
    method = run["method"]
    if (
        run["stage"] != "drive"
        or count != 72
        or len(rows) != count
        or dt != 0.5
        or not run["load_pn_nm"]
        or steps * run["step_fs"] * 0.001 != dt
        or run["samples"] != 1 + steps * count
    ):
        raise ValueError("Expected 72 complete motor intervals")
    decisions = []
    previous = 1.0
    for i, row in enumerate(rows):
        if (
            row["run"] != key
            or row["method"] != method
            or row["start_step"] != steps * i
            or row["end_step"] != steps * (i + 1)
            or row["time_ps"] != i * dt
        ):
            raise ValueError("Disordered decision or wrong run")
        if not math.isclose(row["average"], previous, abs_tol=1e-10, rel_tol=0):
            raise ValueError("Averaged sensor must use the preceding interval")
        reading = Reading(row["time_ps"], row["instant"], row["average"])
        value = reading.command(method, **params)
        clipped = value <= 1e-10 or value >= params["limit"] - 1e-10
        if (
            not math.isclose(row["command"], value, abs_tol=1e-10, rel_tol=0)
            or row["clipped"] != clipped
        ):
            raise ValueError("Torque is inconsistent with the selected sensor")
        outcome = Outcome(**{k: row[k] for k in Outcome.__dataclass_fields__})
        if not all(math.isfinite(x) for x in vars(outcome).values()) or outcome.peak_nn < 0:
            raise ValueError("Missing motion or force measurement")
        decisions.append(Decision(reading, row["command"], outcome))
        previous = outcome.drive
    return Trajectory(
        name=key,
        method=method,
        load_pn_nm=run["load_pn_nm"],
        step_fs=run["step_fs"],
        **params,
        decisions=tuple(decisions),
    )


def trajectories(db):
    """Pair only the runs and intervals tables. Keep a whole history as one unit."""
    runs = {}
    rows = {}
    for batch in db.batches("runs", "train"):
        for row in batch.to_pylist():
            name = row["run"]
            if name in runs:
                raise ValueError("Duplicate motor history")
            runs[name] = row
            rows[name] = []
    for batch in db.batches("intervals", "train"):
        for row in batch.to_pylist():
            if row["run"] not in runs:
                raise ValueError("Unknown motor history")
            rows[row["run"]].append(row)
    for name, run in runs.items():
        yield decode(run, rows[name])
