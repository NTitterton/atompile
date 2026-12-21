"""Locate phase excursions on the output shaft, with an exposure count for each sector."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.transmission.governor_data import Library

PLAN = Path("configs/tooth-index.json")
SECTOR = 11
N = 32


def position(samples, period, when):
    """Nearest reading in integer integration ticks. Resolve a half interval backward."""
    step = round(when / period)
    width = round(1 / period)
    interval, sub = divmod(step, width)
    pos = interval + int(sub * 2 > width)
    if (
        not math.isclose(period * step, when, abs_tol=1e-9, rel_tol=0.0)
        or not 0 <= step <= (len(samples) - 1) * width
    ):
        raise ValueError("Event off integration grid")
    left = interval
    right = interval + int(sub > 0)
    return dict(
        sample=pos,
        pitch=float(samples[pos]),
        sector=int(samples[pos]),
        stable=int(samples[left]) == int(samples[right]),
    )


def observation(trial):
    row = trial.info
    dt = row["dt_ps"]
    tr = trial.state
    intervals = trial.interval
    n = len(trial)
    if n != 4800 or dt not in (0.01, 0.005) or not np.array_equal(tr["time_ps"], np.arange(n + 1)):
        raise ValueError("Expected the original 1 ps recordings")
    pos = np.remainder(tr["follower_rad"] / (math.tau / N), N)
    lo, hi = intervals["min_phase_teeth"], intervals["max_phase_teeth"]
    mark = np.r_[abs(tr["phase_teeth"][0]), np.maximum(abs(lo), abs(hi))]
    i = int(np.argmax(mark))
    width = round(1 / dt)
    when = ((i - 1) * width + int(intervals["peak_phase_tick"][i - 1])) * dt if i else 0.0
    hit = np.flatnonzero(intervals["over_count"])
    first = (
        (int(hit[0]) * width + int(intervals["first_over_tick"][hit[0]])) * dt if len(hit) else None
    )
    if (
        first != row["first_ps"]
        or when != row["peak_ps"]
        or not np.isclose(mark[i], row["peak_phase_teeth"], rtol=0, atol=1e-11)
        or (first is not None) != ("phase" in row["failures"].split())
    ):
        raise ValueError("Different event or sector")
    exposure = np.bincount(pos[:-1].astype(int), minlength=N)
    return dict(
        id=row["id"],
        index=row["index"],
        dt_ps=dt,
        load_pn_nm=row["load_pn_nm"],
        seating=row["seating"],
        speed=row["speed"],
        admissible=row["admissible"],
        exposure=exposure.tolist(),
        peak_ps=float(when),
        peak=position(pos, dt, when),
        first_ps=first,
        first=position(pos, dt, first) if len(hit) else None,
    )


def group(samples):
    failures = [e for e in samples if e["first"] is not None]
    times = np.sum([e["exposure"] for e in samples], axis=0)
    failing = np.sum([e["exposure"] for e in failures], axis=0) if failures else np.zeros(N, int)
    if int(times.sum()) != 4800 * len(samples) or int(failing.sum()) != 4800 * len(failures):
        raise ValueError("Unassigned time")
    result = dict(
        launches=len(samples),
        phase_failures=len(failures),
        intervals=times.tolist(),
        failed_intervals=failing.tolist(),
        visits=sum(r["exposure"][SECTOR] > 0 for r in samples),
        successful_visits=sum(r["exposure"][SECTOR] > 0 and r["admissible"] for r in samples),
    )
    for name in ("peak", "first"):
        counts = [e[name]["sector"] for e in failures]
        angles = [e[name]["pitch"] for e in failures]
        result[name] = dict(
            counts=np.bincount(np.asarray(counts, dtype=int), minlength=N).tolist(),
            low=min(angles, default=None),
            high=max(angles, default=None),
            stable=sum(e[name]["stable"] for e in failures),
            in_sector=counts.count(SECTOR),
        )
    return result


def measure(trials):
    data = [observation(trials[r["id"]]) for r in trials.episodes()]
    all_ = {(r["load_pn_nm"], r["dt_ps"], r["index"], r["seating"], r["speed"]) for r in data}
    if len(data) != 144 or len(all_) != 144:
        raise ValueError("Incomplete or repeated launches")
    outcomes = {}
    for dt in (0.005, 0.01):
        groups = {}
        for name, load in [("negative", -1620), ("positive", 1620)]:
            samples = [r for r in data if r["dt_ps"] == dt and r["load_pn_nm"] == load]
            if len(samples) != 36:
                raise ValueError("Unbalanced groups")
            groups[name] = group(samples)
        outcomes[str(dt)] = groups
    return dict(
        source=trials.sha256,
        plan=digest(PLAN),
        reader=digest(Path(__file__)),
        sector=SECTOR,
        groups=outcomes,
        observations=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, default=Path("reports/phase-sector.json"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.data.resolve()):
        p.error("Choose a separate report location")
    report = measure(Library(args.data, sha256=args.sha256))
    if not args.verify and not args.out.exists():
        atomic_json(args.out, report)
    if json.loads(args.out.read_bytes()) != report:
        raise ValueError("Changed angular events")
    for dt, groups in report["groups"].items():
        row = groups["negative"]
        print(
            dt,
            row["peak"]["in_sector"],
            "of",
            row["phase_failures"],
            "in sector",
            row["failed_intervals"][SECTOR],
            "of",
            sum(row["failed_intervals"]),
            "intervals",
        )
