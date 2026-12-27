"""Compare warm, fixed-coordinate force predictions in paired sets of gears."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bevel_forces as runner
import numpy as np

from atompile.fetch import digest
from nanollm.bevel import force_stats
from nanollm.bevel import forcecheck as fc
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save

PARENT = Path("reports/bevel-flex.json")
REPORT = Path("reports/bevel-forces.json")


def check_parent(measured):
    parent = json.loads(PARENT.read_bytes())["supports"]["anchors"]["contrasts"]
    for mode, key in (("anchors", "settled"), ("rigid", "rigid")):
        for kind in ("matched", "own"):
            ref = parent[kind][key]["mesh_nn"]
            now = measured["contrasts_nn"][mode][kind]["airebo"]
            if (
                ref["cases"] != now["cases"]
                or ref["comparisons_per_case"] != now["pose_pairs"]
                or not np.allclose(
                    now["per_installation"], ref["per_installation"], rtol=0.0, atol=2e-9
                )
            ):
                raise ValueError("AIREBO assembly loads do not reproduce the parent study")


def report(rows, receipt, recipe):
    seen = {r["state"]["state_id"]: r["prediction"] for r in rows}
    flagged = [
        r["state"]["state_id"]
        for r in rows
        if max(r["imbalance_nn"]) > fc.settings()["checks"]["max_imbalance_nn"]
    ]
    if receipt != dict(
        run=fingerprint(recipe),
        states=len(seen),
        outputs=fingerprint(seen),
        imbalance_flags=flagged,
    ):
        raise ValueError("Predictions or force balance flags changed")
    result = force_stats.analyze(rows)
    check_parent(result)
    return dict(
        predictions=receipt,
        comparison=fc.PIN,
        source=digest(PARENT),
        analysis=digest(Path(force_stats.__file__)),
        **result,
    )


def predictions(data, root, check):
    run = fingerprint(runner.identity(check))
    for frame in fc.frames(data):
        path = root / (frame.info["state_id"] + ".npz")
        yield frame, fc.load(path, frame.info, run)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=fc.RUNS)
    ap.add_argument("--check", type=Path, default=fc.CALIBRATION)
    ap.add_argument("--output", type=Path, default=REPORT)
    ap.add_argument("--data", type=Path, default=fc.DATA)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    data = fc.inputs(a.data)
    runner.run(data, a.check, a.root, verify=True)
    receipt = json.loads((a.root / "receipt.json").read_bytes())
    rows = [
        force_stats.state(frame, *values) for frame, values in predictions(data, a.root, a.check)
    ]
    result = report(rows, receipt, runner.identity(a.check))
    if a.verify:
        compare_lock(json.loads(a.output.read_bytes()), result)
    else:
        save(a.output, result)
    print(result["states"], "structures", result["vectors"], "atomic forces")
    for key, v in result["contrasts_nn"]["anchors"]["matched"].items():
        print(
            key,
            round(v["reference"], 6),
            round(v["selected"], 6),
            round(v["delta"], 6),
            v["interval"],
        )


if __name__ == "__main__":
    main()
