"""Check a multi-track screen against the two-track development controls and retain every run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import flywheel_report as fw
import reducer_match as base
import stack_screen as screen

from atompile.fetch import atomic_json, digest

DEVELOPMENT = "41408c767d81dea6fa83d72fc35d15fa65ef2e3263486156a87a391aa1551609"
NAME = "stack-screen"


def control(trial, original, results):
    target = asdict(replace(trial, design=replace(trial.design, stagger=0.5)))
    prior = [
        r
        for r in original
        if r["setting"] == [100, 0.3, trial.design.gain] and r["trial"] == target
    ]
    if len(prior) != 1 or any(
        results[key] != prior[0][key]
        for key in ("condition", "atoms", "axial_gap", "passive_sites", "run")
    ):
        raise ValueError("Two-track control differs")


def flatten(i, trial, tracks, row, source):
    m = row["run"]
    n = len(tracks.stagger)
    q = trial.request()
    expected = asdict(q)
    expected.update(loads=list(q.loads), start=0)
    error = row["contact_error"]
    if (
        row["source"] != source
        or row["trial"] != asdict(trial)
        or row["layout"] != json.loads(json.dumps(asdict(tracks)))
        or row["condition"] != trial.condition
        or row["passive_sites"] != 63886
        or not all(
            math.isfinite(x) and x > screen.stack.MIN_GAP
            for x in (row["axial_gap"], row["track_gap"])
        )
        or row["atoms"] != n * 67172 + 63886
        or (error is None) != (m["status"] == "unseated")
        or (error is not None and not 0 <= error < 1e-8)
        or m["request"] != expected
        or m["pitches"] != trial.pitches
        or m["dt_ps"] != trial.dt
        or m["clock"] != (-trial.start) % 32
        or m["cold"] != (trial.condition == "reverse")
        or m["ratio"] != 0.25
        or m["admissible"] != (not m["failures"])
        or [m["stiffness_n_m"], m["damping_ratio"], m["gain"]] != [100, 0.3, trial.design.gain]
    ):
        raise ValueError(f"Wrong geometry, control or measurement in run {i}")
    data = fw.flat("development", row)
    data.update(host="Linux", tracks=n, stagger_teeth=1 / n)
    return dict(
        row=i,
        result_sha256=base.fingerprint(row),
        track_gap_angstrom=row["track_gap"],
        spacing_angstrom=tracks.separation,
        phases=" ".join(map(str, tracks.stagger)),
        offsets=" ".join(map(str, tracks.axial)),
        max_contact_error=error,
        delivery_with_failures=base.drive.value(m),
        **data,
    )


def group(rows):
    measured = [r for r in rows if r["status"] != "unseated"]
    forces = [r["peak_reaction_nn"] for r in measured]
    return dict(
        rows=len(rows),
        passing=sum(r["admissible"] for r in rows),
        completed=sum(r["status"] == "completed" for r in rows),
        failures=dict(Counter(fail for r in rows for fail in r["failures"].split())),
        peak_nn=[min(forces), max(forces)] if forces else None,
        under_limit=sum(f <= 8 for f in forces),
        mean_credit=sum(r["delivery_with_failures"] for r in rows) / len(rows),
    )


def analyze(root, development):
    ref = base.read(development)
    if ref["sha256"] != DEVELOPMENT or base.fingerprint(ref["rows"]) != DEVELOPMENT:
        raise ValueError("Wrong development table")
    source = dict(
        snapshot=base.setup()["snapshot"],
        builder=digest(Path(screen.stack.__file__)),
        script=digest(Path(screen.__file__)),
        kernel=ref["plan"]["sources"]["_coupled.so"],
    )
    files = sorted(root.glob("*.json"))
    schedule = list(screen.familiar())
    if [p.name for p in files] != [f"{i:03d}.json" for i in range(len(schedule))]:
        raise ValueError("Incomplete or extra trials")
    rows = []
    for i, (path, (trial, tracks)) in enumerate(zip(files, schedule, strict=True)):
        raw = base.read(path)
        if len(tracks.stagger) == 2:
            control(trial, ref["rows"], raw)
        rows.append(flatten(i, trial, tracks, raw, source))
    summary = dict(
        source=source,
        development=DEVELOPMENT,
        reference_runs=sum(r["tracks"] == 2 for r in rows),
        rows=len(rows),
        steps=sum(r["steps"] for r in rows),
        largest_contact_error=max(
            r["max_contact_error"] for r in rows if r["max_contact_error"] is not None
        ),
        tracks={},
    )
    for n in (2, 3, 4):
        subset = [r for r in rows if r["tracks"] == n]
        summary["tracks"][str(n)] = dict(
            all=group(subset),
            **{
                k: group([r for r in subset if r["condition"] == k])
                for k in ("nominal", "overload", "reverse")
            },
        )
    return summary, rows


def save(out, summary, rows):
    out.mkdir(exist_ok=True, parents=True)
    csv_path = out / (NAME + ".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(out / (NAME + ".json"), dict(sha256=digest(csv_path), **summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--root", type=Path, default=Path("runs") / NAME)
    p.add_argument("--development", type=Path, default=base.RUNS / "development.json")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.root.resolve()):
        p.error("Keep the report separate from the observed runs")
    summary, rows = analyze(a.root, a.development)
    save(a.out, summary, rows)
    for n, d in summary["tracks"].items():
        print(n, d["all"])


if __name__ == "__main__":
    main()
