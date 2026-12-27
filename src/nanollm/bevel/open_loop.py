"""Fixed torque and command exchanges on recorded flexible motor histories."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import dynamics
from .launch_checks import same

PLAN = Path("configs/bevel-open-loop.json")
PIN = "323ef4b419fadafebcf3193f9d5c5d702ff68387e1a1e4f8023fbe340564e5c6"
SWITCH = 49
COUNT = 72


def settings():
    config = json.loads(PLAN.read_bytes())
    if (
        digest(PLAN) != PIN
        or config["interval_ps"] * SWITCH != config["switch_ps"]
        or config["interval_ps"] * COUNT != config["duration_ps"]
        or config["checkpoint_ps"] * 2 != config["interval_ps"]
    ):
        raise ValueError("Unexpected interval or switch")
    return config


def command_table(record, method, source, donor):
    """Ratios only. Retain the last applied ratio as the unused terminal command."""

    def read(name):
        rows = record[name]["metrics"]["intervals"]
        if len(rows) != COUNT or [r["time_ps"] for r in rows] != [i * 0.5 for i in range(COUNT)]:
            raise ValueError("Incomplete or disordered command history")
        values = [r["command"] for r in rows]
        if any(not 0.0 <= v <= 2.0 for v in values):
            raise ValueError("Outside motor bounds")
        return values

    original = read(source)
    if method == "constant" and donor is None:
        applied = [settings()["constant_ratio"]] * COUNT
        if applied[0] != original[0]:
            raise ValueError("The first command must match the original drive")
    elif method == "crossed" and donor and source != donor:
        applied = original[:SWITCH] + read(donor)[SWITCH:]
    else:
        raise ValueError("Expected a constant command or a different torque schedule")
    return tuple([*applied, applied[-1]])


def torque(system, table, k):
    """Torque after the measurement at block k. Gains in the reference law are irrelevant."""
    if not 0 <= k <= 2 * COUNT or len(table) != COUNT + 1 or k % 2:
        raise ValueError("Torque updates require a motor interval boundary")
    return float((system.trial.load / dynamics.TORQUE) * table[k // 2])


def verify_trace(trace, columns, system, table, k, *, original=False):
    """The last sample of an even block acts on the following interval."""
    if not 0 <= k <= 2 * COUNT or system.stride % 2:
        raise ValueError("Invalid block or stride")
    half = system.stride // 2
    ids = np.arange((k - 1) * half + 1, k * half + 1) if k else np.array([0])
    if trace.shape != (len(ids), len(columns)):
        raise ValueError("Truncated trace")
    same(trace[:, columns.index("time_ps")], ids * system.dt, 1.0e-11, "block time")
    observed = trace[:, columns.index("command_ev")]
    expected = np.asarray(table)[ids // system.stride] * (system.trial.load / dynamics.TORQUE)
    same(observed, expected, 1.0e-10 if original else 0.0, "recorded torque")


def compare_transition(actual, expected, columns, *, switch):
    """No state or already-applied command is allowed to change at the branch point."""
    current_key, current = actual
    parent_key, parent = expected
    col = columns.index("command_ev")
    rows = current["trace"].copy()
    if switch:
        rows[-1, col] = parent["trace"][-1, col]
    if (
        current_key != parent_key
        or set(current) != set(parent)
        or not np.array_equal(rows, parent["trace"])
        or any(not np.array_equal(current[k], parent[k]) for k in current if k != "trace")
    ):
        raise ValueError("Motion changed before exchanging commands")


def partition(coarse, from_refined, from_coarse, refined):
    """Rows by history and timestep. Columns by applied schedule."""
    grid = np.asarray([[coarse, from_refined], [from_coarse, refined]], dtype=float)
    if grid.shape != (2, 2) or not np.isfinite(grid).all():
        raise ValueError("Four measured responses required")
    row_delta = grid[1] - grid[0]
    col_delta = grid[:, 1] - grid[:, 0]
    total = float(refined - coarse)
    state = float(row_delta.mean())
    schedule = float(col_delta.mean())
    if not math.isclose(total, state + schedule, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Inconsistent diagonal difference")
    return dict(
        cells=grid.tolist(),
        history_and_step=state,
        commands=schedule,
        within_history=col_delta.tolist(),
        within_commands=row_delta.tolist(),
        total=total,
    )
