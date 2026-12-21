"""Time and count tooth-phase excursions in the frozen speed-controller replay."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import governor_trace as replay
import numpy as np

from atompile.fetch import digest

LIMIT = 0.30
REPORT = "governor-events.json"
EVENTS = "governor-events.csv"
read = replay.study.base.read
fingerprint = replay.study.fingerprint


def events(x, dt, pitch):
    """Use right endpoints. A crossing inside a step has only tick resolution."""
    n = len(x["phase_teeth"]) - 1
    space = float(x["time_ps"][1])
    width = round(space / dt)
    if n < 1 or width < 1 or abs(space - dt * width) > 1e-12:
        raise ValueError("Invalid action period")
    boundaries = x["phase_teeth"]
    lo, hi = x["min_phase_teeth"][:-1], x["max_phase_teeth"][:-1]
    magnitude = np.maximum(abs(lo), abs(hi))
    peak = int(np.argmax(magnitude))
    if abs(boundaries[0]) >= magnitude[peak]:
        when = 0.0
        value = float(boundaries[0])
    else:
        when = (peak * width + int(x["peak_phase_tick"][peak])) * dt
        value = float(hi[peak] if abs(hi[peak]) >= abs(lo[peak]) else lo[peak])
    first = x["first_over_tick"][:-1]
    over = x["over_count"][:-1]
    onsets = x["excursions"][:-1]
    starts = int(onsets.sum())
    sampled = abs(boundaries) > LIMIT
    # An excursion that starts and ends before the next sensor reading is invisible.
    # If the boundary is still over, only the last new one could be seen there.
    visible = int(((onsets > 0) & sampled[1:]).sum())
    if (
        sampled[0]
        or np.any(onsets > over)
        or np.any((~sampled[:-1] & sampled[1:]) & (onsets == 0))
        or np.any((onsets == 0) & ~sampled[:-1] & (over > 0))
        or np.any((over == 0) != (first == -1))
        or np.any((magnitude > LIMIT) != (over > 0))
        or np.any(sampled[1:] & (over == 0))
        or np.any((onsets > 0) & sampled[:-1] & (over >= width))
    ):
        raise ValueError("Inconsistent phase crossings")
    hit = first > 0
    first_ps = band = None
    if hit.any():
        i = int(hit.argmax())
        first_ps = (i * width + int(first[i])) * dt
        if first_ps <= pitch:
            band = "first_pitch"
        elif first_ps <= pitch * 8:
            band = "rest_of_first_driver_turn"
        else:
            band = "later"
    return dict(
        peak_ps=when,
        signed_peak_teeth=value,
        sample_peak_teeth=float(abs(boundaries).max()),
        first_ps=first_ps,
        band=band,
        first_sample_ps=float(x["time_ps"][sampled.argmax()]) if sampled.any() else None,
        over_steps=int(over.sum()),
        over_ps=float(over.sum()) * dt,
        over_intervals=int((over > 0).sum()),
        outside_readings=int(sampled.sum()),
        excursions=starts,
        unseen=starts - visible,
        intervals_with_both_signs=int(((hi > LIMIT) & (lo < -LIMIT)).sum()),
    )


def label(job, entry):
    seat, (_, index, trial) = job
    m = entry["run"]
    return (trial.dt, trial.request().loads[0], seat, "at-rest" if m["cold"] else "moving", index)


def summarize(key, job, entry, values):
    m = entry["run"]
    x = replay.check_episode(values, m)
    row = replay.measurements.flatten(label(job, entry), entry)
    event = events(x, m["dt_ps"], m["request"]["pitch_ps"])
    if (
        (event["excursions"] > 0) != ("phase" in m["failures"])
        or abs(abs(event["signed_peak_teeth"]) - m["peak_phase_teeth"]) > 1e-11
        or event["intervals_with_both_signs"] > 0
    ):
        raise ValueError("Phase analysis disagrees with the saved test")
    return dict(id=key, **row, **event)


def summary(rows):
    crossing = [r for r in rows if r["excursions"] > 0]
    missed = [r for r in crossing if r["first_sample_ps"] is None]
    phase = [r for r in crossing if r["failures"] == "phase"]

    def bands(group):
        return dict(sorted(Counter(r["band"] for r in group).items()))

    def stats(v):
        if len(v) == 0:
            return None
        return dict(min=min(v), median=float(np.median(v)), max=max(v))

    return dict(
        launches=len(rows),
        passed=sum(r["admissible"] for r in rows),
        phase=len(crossing),
        phase_alone=len(phase),
        first_by_band=bands(crossing),
        alone_by_band=bands(phase),
        first_ps=stats([r["first_ps"] for r in crossing]),
        duration_ps=stats([r["over_ps"] for r in crossing]),
        excursion_count=sum(r["excursions"] for r in crossing),
        invisible_excursions=sum(r["unseen"] for r in crossing),
        invisible_launches=len(missed),
        first_sample_delay_ps=stats(
            [
                r["first_sample_ps"] - r["first_ps"]
                for r in crossing
                if r["first_sample_ps"] is not None
            ]
        ),
        peak_above=sum(r["signed_peak_teeth"] > 0 for r in crossing),
        peak_below=sum(r["signed_peak_teeth"] < 0 for r in crossing),
        largest_missed_amplitude=max(
            abs(r["signed_peak_teeth"]) - r["sample_peak_teeth"] for r in rows
        ),
    )


def compare(rows):
    grouped = defaultdict(dict)
    for r in rows:
        key = r["index"], r["load_pn_nm"], r["seating"], r["speed"]
        if r["dt_ps"] in grouped[key]:
            raise ValueError("Duplicate resolution")
        grouped[key][r["dt_ps"]] = r
    if len(grouped) != 72 or any(set(v) != {0.005, 0.01} for v in grouped.values()):
        raise ValueError("Missing paired trajectories")
    pairs = [(v[0.005], v[0.01]) for v in grouped.values()]
    both = [(a, b) for a, b in pairs if a["excursions"] and b["excursions"]]

    def distance(a, b, field):
        return abs(a[field] - b[field])

    return dict(
        pairs=len(pairs),
        crossings_both=len(both),
        crossings_one=sum(bool(a["excursions"]) != bool(b["excursions"]) for a, b in pairs),
        same_band=sum(a["band"] == b["band"] for a, b in both),
        same_sign=sum(a["signed_peak_teeth"] * b["signed_peak_teeth"] > 0 for a, b in both),
        max_first_difference_ps=max((distance(a, b, "first_ps") for a, b in both), default=None),
        max_duration_difference_ps=max((distance(a, b, "over_ps") for a, b in both), default=None),
        max_amplitude_difference=max(distance(a, b, "peak_phase_teeth") for a, b in pairs),
    )


def directory(root, reports):
    token = fingerprint(
        dict(
            source=digest(reports / replay.measurements.REPORT),
            extractor=digest(Path(replay.__file__)),
        )
    )
    return root / token


def archive(root, reports):
    path = directory(root, reports)
    doc = read(path / "traces.json")
    if doc["context"] != path.name or doc["columns"] != list(replay.NAMES):
        raise ValueError("Different trace header")
    records = list(replay.paths(replay.inputs(reports)))
    if len(doc["files"]) != 144 or set(doc["files"]) != {k for k, _, _ in records}:
        raise ValueError("Incomplete trial set")
    for key, job, entry in records:
        file = path / (key + ".npy")
        if digest(file) != doc["files"][key]:
            raise ValueError("Wrong replay data")
        values = np.load(file, allow_pickle=False)
        yield summarize(key, job, entry, values), values, entry


def analyze(root, reports):
    rows = [row for row, _, _ in archive(root, reports)]
    rows.sort(key=lambda r: (r["dt_ps"], r["load_pn_nm"], r["seating"], r["speed"], r["index"]))
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    document = dict(
        source=digest(reports / replay.measurements.REPORT),
        manifest=digest(directory(root, reports) / "traces.json"),
        method=digest(Path(__file__)),
        threshold_teeth=LIMIT,
        paired=compare(rows),
        by_sign=[],
        cells=[],
    )
    for dt in (0.005, 0.01):
        for load in (-1620, 1620):
            group = [r for r in rows if r["dt_ps"] == dt and r["load_pn_nm"] == load]
            if len(group) != 36:
                raise ValueError("Missing direction")
            document["by_sign"].append(dict(dt_ps=dt, load_pn_nm=load, **summary(group)))
            for seating in ("free", "loaded"):
                for speed in ("at-rest", "moving"):
                    cell = [r for r in group if r["seating"] == seating and r["speed"] == speed]
                    document["cells"].append(
                        dict(
                            dt_ps=dt, load_pn_nm=load, seating=seating, speed=speed, **summary(cell)
                        )
                    )
    return stream.getvalue().encode(), document


def run(root, reports, verify):
    csv_data, summary = analyze(root, reports)
    path = reports / EVENTS
    if not path.exists() and not verify:
        with path.open("xb") as f:
            f.write(csv_data)
    if path.read_bytes() != csv_data:
        raise ValueError("Changed excursions")
    summary["events"] = digest(path)
    result = reports / REPORT
    if not result.exists() and not verify:
        replay.atomic_json(result, summary)
    if read(result) != summary:
        raise ValueError("Different phase summary")
    print(digest(result), json.dumps(summary["paired"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=replay.ROOT)
    p.add_argument("--reports", type=Path, default=replay.REPORTS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.root, args.reports, args.verify)
