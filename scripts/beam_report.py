"""Consolidate the original mount, matched controls and full-turn case study."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears.kinetic import assess
from nanollm.posttrain.moving_arena import MovingBrief, recorded


def screening(brief):
    game = brief.payoffs()
    best = int(game.robust.argmax())
    points = np.asarray(list(itertools.product(range(1, 24), range(1, 12), range(3))))
    enlarged = recorded(brief.mesh).stress(points, brief.load, brief.pitch)
    _, feasible, _ = assess(enlarged, brief.support, brief.goal)
    return dict(
        nominal_possible=int(game.feasible[:, game.center].sum()),
        robust_possible=int(game.feasible.all(1).sum()),
        choices=len(game.actions),
        scenarios=game.feasible.shape[1],
        best=game.actions[best],
        nominal_teacher=game.teacher,
        best_utility=float(game.robust[best]),
        best_passes=int(game.feasible[best].sum()),
        extended_count=len(points),
        extended_robust_possible=int(feasible.all(1).sum()),
        extended_max_passes=int(feasible.sum(1).max()),
    )


def concise(m):
    fields = (
        "status",
        "reason",
        "elapsed_ps",
        "steps",
        "admissible",
        "accurate",
        "utility",
        "peak_reaction_nn",
        "min_r_over_sigma",
        "peak_phase_teeth",
        "ratio_fraction",
        "delivery_fraction",
        "energy_error_fraction",
        "load_work_ev",
    )
    return {k: m[k] for k in fields if k in m}


def result(root, label, source, names):
    data = json.loads((root / label / "report.json").read_bytes())
    if data["input_sha256"] != source or label != data["program"] or list(data["cases"]) != names:
        raise ValueError("Mismatched panel or input")
    for k, m in data["cases"].items():
        path = root / label / k
        record = json.loads(path.with_suffix(".json").read_bytes())
        if record["result"] != m or (
            record["trace_sha256"] and record["trace_sha256"] != digest(path.with_suffix(".npy"))
        ):
            raise ValueError("Modified trajectory")
    return dict(
        program=label,
        axes=data["axes"],
        summary=data["summary"],
        recipe=data["recipe"],
        cases={k: concise(m) for k, m in data["cases"].items()},
    )


def summarize_tandem(folder):
    report = {}
    for stage in ("screen", "panel"):
        root = folder / stage
        receipt = json.loads((root / "summary.json").read_bytes())
        config = json.loads((root / "recipe.json").read_bytes())
        if receipt["recipe"] != digest(root / "recipe.json"):
            raise ValueError("Tandem recipe changed")
        records = [json.loads(p.read_bytes()) for p in root.glob("[0-9]*.json")]
        if len(records) != len(config["placements"]) or any(
            r["signature"] != receipt["recipe"] for r in records
        ):
            raise ValueError("Incomplete track study")
        by_track = receipt["tracks"]
        for k, entry in by_track.items():
            subset = [r for r in records if str(r["cost"]["tracks"]) == k]
            if len(subset) != entry["count"]:
                raise ValueError("Unexpected group count")
            entry["passes_by_case"] = {
                case: sum(r["cases"][case]["admissible"] for r in subset)
                for case in config["conditions"]
            }
            best = next(r for r in subset if r["placement"] == entry["best"])
            entry["selected_mass_and_size"] = best["cost"]
            entry["selected_cases"] = {c: concise(m) for c, m in best["cases"].items()}
        report[stage] = dict(pitches=config["pitches"], dt_ps=config["dt"], **receipt)
    return report


def main(a):
    plan = json.loads(a.config.read_bytes())
    reference = json.loads(Path("reports/beam-reference.json").read_bytes())
    screen = screening(MovingBrief(**plan["brief"]))
    roles = dict(original="original", center="220", short_oracle=screen["best"])
    for path in a.design:
        design = json.loads((path / "design.json").read_bytes())
        b = MovingBrief(**design["request"])
        if design["task"] != "drive" or b != MovingBrief(**plan["brief"]) or path.name in roles:
            raise ValueError("Different design conditions")
        if design["best"] not in b.payoffs().actions:
            raise ValueError("Invalid answer")
        roles[path.name] = design["best"]
    measurements = {
        key: result(a.root, code, reference["source_sha256"], list(plan["cases"]))
        for key, code in roles.items()
    }
    if len({v["recipe"] for v in measurements.values()}) != 1:
        raise ValueError("Simulation recipe changed")
    data = dict(screen=screen, plan_sha256=digest(a.config), measurements=measurements)
    if a.tandem:
        data["tandem"] = summarize_tandem(a.tandem)
    if a.relax:
        trials = {}
        for label in dict.fromkeys(["cad", *roles.values()]):
            file = a.relax / label / "result.json"
            row = json.loads(file.read_bytes())
            if row["dump_sha256"] != digest(file.parent / "relaxed.npy"):
                raise ValueError("Relaxed coordinates changed")
            trials[label] = row
        data["relaxation"] = trials
    atomic_json(a.report, data)
    for name, m in measurements.items():
        print(
            name,
            m["summary"]["completed"],
            m["summary"]["admissible"],
            m["summary"]["mean_utility"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/beam.json"))
    p.add_argument("--root", type=Path, default=Path(".local/beam"))
    p.add_argument("--design", type=Path, nargs="+", default=[])
    p.add_argument("--relax", type=Path)
    p.add_argument("--tandem", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/beam-panel.json"))
    main(p.parse_args())
