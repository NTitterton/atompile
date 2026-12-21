"""Portable moving-load sweeps with loss accounting, short traces and whole-mesh splits."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_TO_PN_NM

from .bank import split_for
from .dynamics import COLUMNS, drive, initialize
from .surface import AXIAL, Grid

# A fast warm start and a run at one third of the angular speed. The resisting
# torque at the intended output speed is fixed separately for each experiment.
LOADS = (-360, -810, -1820, 360, 810, 1820)
SPEEDS = (18.0, 54.0)
DT = 0.02
PITCHES = 2
ROOT = Path(".local/moving")
OUT = Path("artifacts/atompile/gears/moving")
PER_SPAN = len(AXIAL) * len(LOADS) * len(SPEEDS)
METRICS = (
    "initial_phase_teeth",
    "elapsed_ps",
    "ratio_fraction",
    "peak_phase_teeth",
    "phase_std_teeth",
    "min_r_over_sigma",
    "peak_reaction_nn",
    "peak_motor_torque_pn_nm",
    "rms_motor_torque_pn_nm",
    "positive_work_ev",
    "net_work_ev",
    "load_work_ev",
    "delta_energy_ev",
    "energy_error_ev",
    "energy_error_fraction",
    "delivery_fraction",
)
SCHEMA = pa.schema(
    {
        "split": pa.string(),
        "mesh": pa.string(),
        "clock": pa.int16(),
        "span_id": pa.int16(),
        "axial_id": pa.int16(),
        "span_angstrom": pa.float64(),
        "axial_angstrom": pa.float64(),
        "load_pn_nm": pa.int32(),
        "pitch_ps": pa.float64(),
        "dt_ps": pa.float64(),
        "requested_pitches": pa.int16(),
        "cold_start": pa.bool_(),
        "sigma_multiplier": pa.float64(),
        "status": pa.string(),
        "steps": pa.int32(),
        **dict.fromkeys(METRICS, pa.float64()),
        **{"trace_" + key: pa.list_(pa.float32()) for key in COLUMNS},
    },
    metadata={
        b"model": b"rigid C/H, prescribed input, free inertial output with linear viscous load",
        b"trace": b"up to 101 regular frames plus extrema, sorted by time",
    },
)


def sample_trace(trace):
    ids = np.unique(
        np.r_[
            np.linspace(0, len(trace) - 1, min(len(trace), 101), dtype=int),
            np.abs(trace[:, 4]).argmax(),
            np.abs(trace[:, 6]).argmax(),
            trace[:, 8].argmin(),
            trace[:, 9].argmax(),
        ]
    )
    return {"trace_" + name: trace[ids, i].astype("f4") for i, name in enumerate(COLUMNS)}


def play_location(grid, span_id, axial_id, *, loads=LOADS, speeds=SPEEDS):
    mesh = grid.mesh
    span, dz = float(grid.span[span_id]), float(AXIAL[axial_id])
    field = mesh.contacts(mesh.poses(0, grid.clock + np.linspace(-0.35, 0.35, 701), span, dz))
    common = dict(
        split=split_for(mesh.key),
        mesh=mesh.key,
        clock=grid.clock,
        span_id=span_id,
        axial_id=axial_id,
        span_angstrom=span,
        axial_angstrom=dz,
        dt_ps=DT,
        requested_pitches=PITCHES,
        cold_start=False,
        sigma_multiplier=1.0,
    )
    for torque in loads:
        try:
            phase = initialize(mesh, span, dz, grid.clock, torque / EV_TO_PN_NM, 1.0, field=field)
        except ValueError as e:
            code = {
                "No initial collision-free mesh": "blocked",
                "Initial load is outside the engagement": "unseated",
                "Unresolved initial load": "unresolved",
            }.get(str(e))
            if not code:
                raise
            for duration in speeds:
                yield dict(**common, load_pn_nm=torque, pitch_ps=duration, status=code, steps=0)
            continue
        for duration in speeds:
            result = drive(
                mesh,
                span,
                dz,
                grid.clock,
                torque,
                pitch_ps=duration,
                dt=DT,
                pitches=PITCHES,
                phase=phase,
                fast=True,
            )
            row = {**common, **result.metrics, **sample_trace(result.trace)}
            if not np.isfinite([row[key] for key in METRICS if row[key] is not None]).all():
                raise ValueError("Nonfinite trajectory")
            yield row


def recipe(grid):
    h = hashlib.sha256()
    for source in ("dynamics.py", "trajectory.c", "moving.py"):
        h.update(Path(__file__).with_name(source).read_bytes())
    h.update(grid.folder().name.encode())
    return h.hexdigest()


def sweep(grid, *, root=ROOT, workers=4, reserve=10**10):
    if not 1 <= workers <= 24:
        raise ValueError("Use 1 to 24 CPU workers")
    key = recipe(grid)
    cache = root / grid.key / key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def one(i):
        table = cache / f"{i:02d}.parquet"
        log = table.with_suffix(".json")
        if table.exists() and log.exists():
            done = json.loads(log.read_bytes())
            if done["recipe"] != key or done["sha256"] != digest(table):
                raise ValueError("Changed dynamics cache")
            return table, done
        if shutil.disk_usage(cache).free < reserve:
            raise ValueError("Insufficient disk space for trajectories")
        rows = [r for j in range(len(AXIAL)) for r in play_location(grid, i, j)]
        if len(rows) != PER_SPAN:
            raise ValueError("Missing placements")
        tmp = table.with_suffix(f".{os.getpid()}.tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp, compression="zstd")
        info = dict(
            recipe=key,
            sha256=digest(tmp),
            count=len(rows),
            states=dict(Counter(r["status"] for r in rows)),
            steps=sum(r["steps"] for r in rows),
        )
        tmp.replace(table)
        atomic_json(log, info)
        return table, info

    paths = []
    cases = steps = 0
    totals = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = [pool.submit(one, i) for i in range(len(grid.span))]
        for future in as_completed(work):
            path, stats = future.result()
            cases += stats["count"]
            steps += stats["steps"]
            totals.update(stats["states"])
            paths.append(path)
            print(
                f"{grid.key} {len(paths)}/{len(work)}. {cases:,} runs, {steps:,} steps in {time.monotonic() - start:.1f}s",
                flush=True,
            )
    return sorted(paths), dict(recipe=key, count=cases, steps=steps, states=dict(totals))


def export(grid: Grid, *, workers=4, root=ROOT, out=OUT, reserve=10**10):
    parts, report = sweep(grid, root=root, workers=workers, reserve=reserve)
    target = out / split_for(grid.mesh.key) / (grid.key + ".parquet")
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
            for i, path in enumerate(parts):
                table = pq.ParquetFile(path).read()
                if len(table) != PER_SPAN or set(table["span_id"].to_pylist()) != {i}:
                    raise ValueError("Wrong trajectory group")
                writer.write_table(table)
        if pq.ParquetFile(tmp).metadata.num_rows != report["count"]:
            raise ValueError("Missing trajectories")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    report.update(key=grid.key, sha256=digest(target), bytes=target.stat().st_size)
    atomic_json(root / "reports" / (grid.key + ".json"), report)
    return report
