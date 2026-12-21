"""Replay two installations of the chosen bevel assembly and its two controls."""

import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

import bevel_play
import numpy as np

from nanollm.bevel import command, study, view

MOUNTS = {"selected": "Selected", "reference": "Pilot", "zero_input": "Unrotated"}
CASES = (1, 0)


def comparisons():
    """Take the first two test cases in both directions. Keep the finer main step."""
    cfg = study.settings()
    records, roles, _ = bevel_play.records("testing", cfg)
    plan = study.jobs(cfg, "testing", bevel_play.sim.previous("testing"))
    ref = {
        (r["index"], r["case"], r["trial"]["load"] > 0): r
        for r in records
        if r["trial"]["dt"] == 0.005
    }
    plans = {
        (j.indices[0], j.case): (j.program(cfg), j.trial)
        for j in plan
        if j.trial.load > 0 and j.trial.dt == 0.005
    }
    for case in CASES:
        for role, label in MOUNTS.items():
            index = roles[role]
            design, trial = plans[index, case]
            rows = [ref[index, case, sign] for sign in (True, False)]
            if rows[0]["design"] != asdict(design) or rows[0]["trial"] != asdict(trial):
                raise ValueError("Different planned installation")
            yield case, index, label, design, trial, rows


def check(original, observed):
    if observed.keys() - {"trace"} != original.keys() - {"case", "index"}:
        raise ValueError("Incomplete comparison")
    for k, expected in original.items():
        if k in ("index", "case"):
            continue
        if k == "peak_nn":
            if observed[k].keys() != expected.keys():
                raise ValueError("Different reactions")
            for name, peak in expected.items():
                np.testing.assert_allclose(observed[k][name], peak, atol=2e-7, rtol=1e-6)
        elif isinstance(expected, float):
            np.testing.assert_allclose(observed[k], expected, atol=2e-7, rtol=1e-6)
        elif observed[k] != expected:
            raise ValueError(f"Different {k}")


def series(item):
    return np.frombuffer(base64.b64decode(item["values"]), dtype="<f4").reshape(item["count"], 8)


def synchronize(block):
    """Include all three sets of peaks. Switching mounts must preserve the exact time."""
    steps = set()
    for item, _, row in block:
        peaks = series(item)[item["marks"], 0].astype(float)
        steps.update(np.rint(peaks / row["dt_ps"]).astype(int))
    clock = None
    for item, path, row in block:
        item.update(view.sample(path, row, include=steps))
        times = series(item)[:, 0]
        if clock is not None and not np.array_equal(times, clock):
            raise ValueError("Different clocks on comparison")
        clock = times


def replay(folder, measure):
    entries = []
    slices = {}
    for case, index, label, design, trial, rows in comparisons():
        part = folder / f"{case}-{index}"
        if measure and not part.exists():
            command.measure(part, design, trial, both=True, progress=True)
        saved = json.loads((part / "result.json").read_bytes())
        if saved["gates"] != command.settings()["gates"]:
            raise ValueError("Different limits")
        for expected, observed in zip(rows, saved["launches"], strict=True):
            check(expected, observed)
        batch = view.session(part, label, saved)
        for item, row in zip(batch, saved["launches"], strict=True):
            item["inspection"] = dict(case=case, index=index)
            slices.setdefault((case, item["goal"]), []).append((item, part / row["trace"], row))
            entries.append(item)
    for block in slices.values():
        synchronize(block)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Unused .html path")
    p.add_argument("--runs", type=Path, default=Path("runs/selected-bevel"))
    p.add_argument("--measure", action="store_true", help="Run any missing launch pairs")
    a = p.parse_args()
    if a.out.exists() or a.out.suffix != ".html":
        p.error("Choose a new .html file")
    items = replay(a.runs, a.measure)
    view.render(items, a.out)
    print(a.out, sum(w["count"] for w in items), "frames", a.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
