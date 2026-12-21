"""Reproduce ten nominal launches and inspect both shafts under the five drive laws."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import bounded_bevel as experiment
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import command, view
from nanollm.gears.tournament import fingerprint

OUTPUT = Path("reports/bounded-bevel-examples.json")
PRESETS = {
    "feedback": "Feedback",
    "limited": "Tighter cap",
    "fixed": "Fixed bias",
    "nominal": "Nominal",
    "pilot_inertia": "8× inertia",
}


def archive(root=None):
    settings, base = experiment.settings()
    full = list(experiment.agenda(settings, base))
    jobs = [j for j in full if j.stage == "examples"]
    if root is not None:
        meta = experiment.records.read(root / "meta.json")
        token = fingerprint(meta)
        rows = []
        for i, j in enumerate(jobs):
            data = experiment.records.read(root / f"{i:04d}.json")
            r = data["row"]
            if token != data["context"] or experiment.check(settings, base, j, r) != data["sha256"]:
                raise ValueError("Changed nominal measurement")
            rows.append(r)
        record = dict(plan=meta, rows=rows, sha256=fingerprint(rows))
        if not OUTPUT.exists():
            atomic_json(OUTPUT, record)
        if record != experiment.records.read(OUTPUT):
            raise ValueError("Different nominal archive")
    book = experiment.records.read(OUTPUT)
    if book["plan"] != dict(experiment.plan(full), build=book["plan"]["build"]) or book[
        "sha256"
    ] != fingerprint(book["rows"]):
        raise ValueError("Different study or example set")
    for j, row in zip(jobs, book["rows"], strict=True):
        experiment.check(settings, base, j, row)
    print(OUTPUT, digest(OUTPUT), flush=True)
    return jobs, book["rows"]


def replay(folder, jobs, rows, measure):
    result = []
    for preset, label in PRESETS.items():
        path = folder / preset
        pair = [j for j in jobs if j.controller == preset]
        assert len(pair) == 2 and pair[0].trial.load > 0
        j = pair[0]
        if command.controller(preset) != j.setting:
            raise ValueError("Different motor")
        if measure and not path.exists():
            command.measure(path, j.design, j.trial, drive=j.setting, both=True, progress=True)
        rec = json.loads((path / "result.json").read_bytes())
        if rec["motor"] != asdict(j.setting):
            raise ValueError("Different controller or inertia")
        for test, trial in zip(pair, rec["launches"], strict=True):
            (row,) = [
                r for r in rows if r["controller"] == preset and r["trial"] == asdict(test.trial)
            ]
            for k in ("design", "motor", "trial", "status", "steps", "stride", "violations"):
                if row[k] != trial[k]:
                    raise ValueError(f"Changed {k} for {preset}")
            for key, value in row.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(trial[key], value, rtol=1e-5, atol=1e-6)
            for key, value in row["peak_nn"].items():
                np.testing.assert_allclose(trial["peak_nn"][key], value, rtol=1e-5, atol=1e-6)
        result.extend(view.session(path, label, rec))
        print(preset, [item["output_fraction"] for item in result[-2:]], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path, help="Original run directory containing meta.json")
    p.add_argument("--runs", type=Path, default=Path("runs/bevel-motor-replay"))
    p.add_argument("--measure", action="store_true", help="Run missing launch pairs from scratch")
    p.add_argument("--out", type=Path, help="New replay file with .html extension")
    a = p.parse_args()
    if a.out is not None and (a.out.exists() or a.out.suffix != ".html"):
        p.error("Choose a new .html destination")
    if a.measure and not a.out:
        p.error("Select the replay destination with --out")
    tasks, reference = archive(a.collect)
    if a.out is not None:
        entries = replay(a.runs, tasks, reference, a.measure)
        view.render(entries, a.out)
        print(a.out, sum(t["count"] for t in entries), "frames", a.out.stat().st_size, "bytes")
