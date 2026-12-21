"""Inspect or repeat a large-gear pilot with the original warm initial state."""

import argparse
import gzip
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from atompile.fetch import atomic_json, digest
from nanollm.gears import dynamics, parts, retrofit
from nanollm.gears.mount_report import verify_trial
from nanollm.geometry import Atoms

PILOTS = Path("examples/large/pilots.json.gz")
DUTY = dict(load=900, pitch=50, support=8, goal="delivery")
STEP = dict(pitches=32, dt=0.02)


def axes(rotor):
    """First harmonic of the eight outermost radii and a linearized minimax fit."""
    x = rotor.atoms.xyz[:, :2]
    q = np.linalg.norm(x, axis=1)
    tooth = np.rint(np.arctan2(x[:, 1], x[:, 0]) / rotor.period).astype(int) % rotor.teeth
    mark = q > q.max() - 3
    unit = x[mark] / q[mark, None]
    solution = linprog(
        [0, 0, 1], np.c_[-unit, -np.ones(len(unit))], -q[mark], bounds=[(-2, 2), (-2, 2), (0, 200)]
    )
    if not solution.success:
        raise ValueError("Unable to reproduce the axis fit")
    m = np.array([np.sort(q[tooth == i])[-8:].mean() for i in range(rotor.teeth)])
    angle = np.arange(rotor.teeth) * rotor.period
    directions = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    shift = directions.T @ m * 2 / len(m)
    residual = m - m.mean() - directions @ shift
    return dict(
        offsets=[[0.0, 0.0], shift.tolist(), solution.x[:2].tolist()],
        eight_outermost_mean=m.tolist(),
        residual=residual.tolist(),
        max_radius=[float(q[tooth == i].max()) for i in range(rotor.teeth)],
    )


def inspect():
    if digest(PILOTS) != "f0828b2f5a386fb4c5ce0b8f8cf975c86d26abfc9044d04d0a0423d9c3433e11":
        raise ValueError("Different discovery trials")
    record = json.loads(gzip.decompress(PILOTS.read_bytes()))
    if {k: len(r) for k, r in record.items()} != {"scout": 79, "pivot": 360, "edge": 256}:
        raise ValueError("Missing pilot")
    fit = {name: axes(parts.cad(name)) for name in ("S16", "S32")}
    panels = {}
    successes = []
    calls = 0
    for stage, items in record.items():
        summary = {}
        for i, item in enumerate(items):
            a, b, *pivots = item.get("variant", [0, 0])
            period = item.get("pitch", 50)
            trial = item["metrics"]
            if trial["status"] == "unseated":
                trial = dict(steps=0, accurate=False, **trial)
            verify_trial(
                trial,
                [a, b, *item["mount"]],
                dict(start=0, pitch_ps=period),
                STEP,
                DUTY,
                follower_teeth=32,
            )
            counts = summary.setdefault(str(period), Counter())
            counts[trial["status"]] += 1
            calls += trial["steps"]
            if trial["admissible"]:
                counts["passed"] += 1
                successes.append(
                    dict(
                        stage=stage,
                        row=i,
                        program=[a, b, *item["mount"]],
                        pitch_ps=period,
                        axis=pivots or [0, 0],
                        peak_nn=trial["peak_reaction_nn"],
                        delivery=trial["delivery_fraction"],
                    )
                )
        panels[stage] = summary
    return record, dict(
        trials=digest(PILOTS),
        steps=calls,
        duty=DUTY,
        mode=STEP,
        fit=fit,
        panels=panels,
        passed=successes,
    )


def repeat(item, fit):
    a, b, *pivots = item.get("variant", [0, 0])
    d, z, c = item["mount"]
    pair = retrofit.mesh("S16-S32", (a, b))
    shifted = []
    for rotor, name, k in zip(
        (pair.driver, pair.follower), ("S16", "S32"), pivots or (0, 0), strict=True
    ):
        s = fit[name]["offsets"][k]
        atoms = Atoms(rotor.atoms.numbers, rotor.atoms.xyz - np.r_[s, 0.0])
        shifted.append(replace(rotor, atoms=atoms))
    try:
        result = dynamics.drive(
            parts.Mesh(*shifted), d, z, c, 900, pitch_ps=item.get("pitch", 50), fast=True, **STEP
        ).metrics
    except ValueError as err:
        if str(err) != item["metrics"].get("reason"):
            raise
        result = dict(status="unseated", reason=str(err))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path)
    p.add_argument("--repeat", nargs=2, metavar=("STAGE", "INDEX"))
    args = p.parse_args()
    data, summary = inspect()
    if args.report:
        atomic_json(args.report, summary)
    print(summary["panels"])
    if args.repeat:
        stage, i = args.repeat
        if stage not in data or not i.isdecimal() or int(i) >= len(data[stage]):
            p.error("Select a pilot stage and a valid zero-based row")
        trial = data[stage][int(i)]
        print(
            json.dumps(
                dict(original=trial["metrics"], replayed=repeat(trial, summary["fit"])), indent=2
            )
        )
