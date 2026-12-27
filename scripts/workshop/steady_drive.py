"""Why can two gears deliver different work over nearly identical travel?"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import kinetic, tandem
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import game, portable, session, speed

SAMPLE = Path("reports/permanent-example.json")
PICKS = Path("reports/permanent-selection.json")
REPORT = Path("reports/permanent-speed.json")
LABELS = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")


def check(args, *, angles_only=False):
    mesh, mount, case, row = args
    motion = tandem.run(
        mesh,
        mount.shift(case["span_delta"], case["axial_delta"]),
        load_pn_nm=case["load_pn_nm"],
        pitch_ps=case["pitch_ps"],
        pitches=session.TEST["pitches"],
        dt=session.TEST["dt"],
        cold=case["cold"],
        scale=case["scale"],
    )
    if not angles_only:
        compare_lock({k: row[k] for k in motion.metrics}, motion.metrics)
    else:
        m = motion.metrics
        if m["status"] != "completed" or m["steps"] != row["steps"]:
            raise ValueError("Different duration in the independent run")
        duty = game.settings()["duty"]
        obs = {
            k: np.asarray(v if v is not None else np.nan)
            for k, v in m.items()
            if k not in ("mesh", "status")
        }
        obs.update(state=kinetic.STATES.index(m["status"]), completion=1.0)
        if not kinetic.assess(obs, duty["support"], duty["goal"])[1]:
            raise ValueError("Different motion verdict in the independent run")
    errors = speed.crosscheck(row, mesh.follower, motion.trace[:, 2])
    errors["stored_change_ev"] = abs(row["delta_energy_ev"] - motion.metrics["delta_energy_ev"])
    return errors


def inspect():
    source = json.loads(SAMPLE.read_bytes())
    picks = json.loads(PICKS.read_bytes())
    if source["selection"] != digest(PICKS) or set(source["designs"]) != {
        "original",
        "trained",
        "trained_adjusted",
    }:
        raise ValueError("Expected the three committed examples")
    checks = []
    tables = {}
    stress = game.Installation(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for role, run in source["designs"].items():
        state = portable.replay(run["session"], run["result"])
        b = state.first
        fine = run["result"]["refinement"]
        if (
            state.attempts
            or b.program != picks["deployments"][role]
            or state.installation != stress
            or fine["mode"] != session.TEST
        ):
            raise ValueError("Nominal run has changed")
        mesh, mount = game.placement(b, stress)
        rows = game.check(b, stress, session.TEST, fine["measurements"])
        readings = {}
        for label, case, row in zip(LABELS, stress.trials(), rows, strict=True):
            readings[label] = asdict(speed.breakdown(row, mesh.follower))
            checks.append((mesh, mount, case, row))
        total = {
            k: sum(m[k] for m in readings.values())
            for k in (
                "supply_ev",
                "steady_ev",
                "variation_ev",
                "load_ev",
                "returned_ev",
                "stored_ev",
                "residual_ev",
            )
        }
        tables[role] = dict(
            sum=total,
            steady_fraction=total["steady_ev"] / total["supply_ev"],
            brake_fraction=total["load_ev"] / total["supply_ev"],
            cases=readings,
        )
    return dict(
        example=digest(SAMPLE),
        selection=digest(PICKS),
        source=digest(Path(speed.__file__)),
        analysis=digest(Path(__file__)),
        designs=tables,
    ), checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    compare = cli.add_mutually_exclusive_group()
    compare.add_argument(
        "--integrate",
        action="store_true",
        help="Also check the mean and variance against every full output angle trace",
    )
    compare.add_argument(
        "--angles-only",
        action="store_true",
        help="Compare fresh output-angle moments with the archived work. Only report the error in stored energy",
    )
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    report, checks = inspect()
    if a.integrate or a.angles_only:
        with ThreadPoolExecutor(a.workers) as pool:
            errors = list(pool.map(partial(check, angles_only=a.angles_only), checks))
        print("Maximum absolute errors", {k: max(v[k] for v in errors) for k in errors[0]})
    if a.verify or REPORT.exists():
        compare_lock(json.loads(REPORT.read_bytes()), report)
    else:
        atomic_json(REPORT, report)
    print(REPORT, digest(REPORT))


if __name__ == "__main__":
    main()
