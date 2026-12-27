"""Validate the 48-pitch endurance panel on the exact time grid of dynamics.drive.

Keep the original evaluation and single-turn checkers intact. A cold ramp is
added *after* multiplying by 48 in drive(). For a non-power-of-two turn count,
factoring out the period can change the last bit of the step size.
"""

from __future__ import annotations

import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import evaluation as ev
from . import game, league


def grid(pitch, cold, mode):
    """Return the exact simulated and legacy check intervals, or reject a changed count."""
    ramp = pitch if cold else 0.0
    end = pitch * mode["pitches"] + 0.5 * ramp
    expected = pitch * (mode["pitches"] + 0.5 * cold)
    n = math.ceil(end / mode["dt"])
    if n != math.ceil(expected / mode["dt"]) or not 1 <= n <= 5_000_000:
        raise ValueError("Different integration step count")
    return end / n, expected / n


def validation_rows(rows, stress, mode):
    """Compare the true grid bit for bit before running the original checks.

    The factored interval exists only in a temporary view used by verify_trial.
    Never store it, feed it to dynamics or use it for reported measurements.
    """
    view = []
    for row, case in zip(rows, stress.trials(), strict=True):
        if row["status"] == "unseated":
            view.append(row)
            continue
        dt, old = grid(case["pitch_ps"], case["cold"], mode)
        if row["dt_ps"] != dt or not math.isclose(
            row["steps"] * dt, row["elapsed_ps"], abs_tol=1e-9
        ):
            raise ValueError("Mismatched time grid in endurance launch")
        view.append(dict(row, dt_ps=old) if old != dt else row)
    return view


def check(build, stress, mode, rows):
    view = validation_rows(rows, stress, mode) if mode == game.settings()["endurance"] else rows
    game.check(build, stress, mode, view)
    return rows


def verify(row, plan, builds, stress, mode, index):
    raw = row["outcomes"]
    if len(raw) != len(builds):
        raise ValueError("Missing endurance candidates")
    if "grid_check" in row:
        if row["grid_check"] != digest(Path(__file__)):
            raise ValueError("Changed endurance checker")
    else:
        # Rows collected before the correction must pass both versions.
        ev.verify(row, plan, builds, stress, mode, index)
    view = [validation_rows(group, stress, mode) for group in raw]
    ev.verify(dict(row, outcomes=view), plan, builds, stress, mode, index)
    return raw


def assess(root, stage, spec, workers, *, verify_only=False, offset=0, stop=None, reserve=0):
    if stage != "endurance":
        return ev.assess(
            root,
            stage,
            spec,
            workers,
            verify_only=verify_only,
            offset=offset,
            stop=stop,
            reserve=reserve,
        )
    experiment, builds, tests = spec
    plan = fingerprint(experiment)
    mode = game.settings()[stage]
    folder = root / stage
    end = len(tests) if stop is None else stop
    if (
        stage != experiment["stage"]
        or not 0 <= offset < end <= len(tests)
        or not 1 <= workers <= 32
        or not math.isfinite(reserve)
        or reserve < 0
    ):
        raise ValueError("Invalid endurance inputs")
    with league.lock(folder, verify=verify_only), ThreadPoolExecutor(max_workers=workers) as pool:
        origin = league.identity()
        for i in range(offset, end):
            path = ev.record_path(folder, i)
            stress = tests[i]
            if not path.is_file() and not verify_only:
                if shutil.disk_usage(folder).free < reserve * 1e9 + 40_000_000:
                    raise ValueError("Evaluation would violate disk reserve")
                t = time.monotonic()
                futures = [
                    [pool.submit(game.launch, b, stress, mode, j) for j in range(4)] for b in builds
                ]
                outcomes = [[f.result() for f in group] for group in futures]
                row = dict(
                    panel=plan,
                    run=origin,
                    index=i,
                    installation=stress.vector,
                    elapsed=time.monotonic() - t,
                    outcomes=outcomes,
                    grid_check=digest(Path(__file__)),
                )
                verify(row, plan, builds, stress, mode, i)
                league.store(path, row)
                print(
                    stage,
                    i + 1,
                    "of",
                    end,
                    len(builds) * 4,
                    "launches",
                    round(row["elapsed"], 2),
                    flush=True,
                )
            verify(league.restore(path), plan, builds, stress, mode, i)
    print("verified", stage, offset, end, plan, flush=True)


def read(root, stage, spec):
    if stage != "endurance":
        return ev.read(root, stage, spec)
    experiment, builds, tests = spec
    folder = root / stage
    plan = fingerprint(experiment)
    mode = game.settings()[stage]
    paths = [ev.record_path(folder, i) for i in range(len(tests))]
    if stage != experiment["stage"] or set(folder.glob("*.json.gz")) != set(paths):
        raise ValueError("Incomplete panel")
    records, stamps = [], []
    for i, (s, path) in enumerate(zip(tests, paths, strict=True)):
        row = league.restore(path)
        records.append(verify(row, plan, builds, s, mode, i))
        stamps.append(fingerprint(row))
    return records, dict(experiment=experiment, inputs=fingerprint(stamps))
