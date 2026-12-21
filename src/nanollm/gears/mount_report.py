"""Replay a finite designer/challenger experiment and compare locked strategies."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.synthesis.outcomes import work

from . import exchange, kinetic, tandem, tournament
from . import mount_game as game

COMPARISONS = (
    ("pure", "pure_uncut"),
    ("modal", "modal_uncut"),
    ("pure", "trim_league"),
    ("modal", "trim_league"),
    ("portfolio", "trim_league"),
    ("pure", "mean"),
    ("pure", "nominal"),
    ("portfolio", "mean"),
    ("portfolio", "pure"),
    ("portfolio", "modal"),
)


def verify_trial(row, move, case, mode, duty, *, follower_teeth=16):
    """Check the requested placement, time grid, work balance and acceptance rules."""
    if row["status"] == "unseated":
        if (
            row["steps"] != 0
            or row["accurate"]
            or row["admissible"]
            or row["utility"] != -1
            or not row.get("reason")
        ):
            raise ValueError("Unseated rotor received a measurement")
        return
    pitch, cold = case.get("pitch_ps", duty["pitch"]), case.get("cold", False)
    duration = pitch * (mode["pitches"] + 0.5 * cold)
    n = math.ceil(duration / mode["dt"])
    dt = duration / n
    steps = row["steps"]
    expected = dict(
        clock=(move[4] - case["start"]) % follower_teeth,
        span_angstrom=move[2] + case.get("span_delta", 0),
        axial_angstrom=move[3] + case.get("axial_delta", 0),
        pitch_ps=pitch,
        cold_start=cold,
        load_pn_nm=case.get("load_pn_nm", duty["load"]),
        requested_pitches=mode["pitches"],
        dt_ps=dt,
        sigma_multiplier=case.get("scale", 1),
    )
    if (
        any(row[k] != v for k, v in expected.items())
        or not 0 <= steps <= n
        or row["status"] == "completed"
        and steps != n
        or not math.isclose(steps * dt, row["elapsed_ps"], abs_tol=1e-9)
    ):
        raise ValueError("Different installation or operating condition")
    positive, useful, delta = row["positive_work_ev"], row["load_work_ev"], row["delta_energy_ev"]
    error = row["net_work_ev"] - useful - delta
    fraction = abs(error) / max(1e-8, positive, useful, abs(delta))
    supply = positive + max(-delta, 0)
    measured = supply > 1e-10 and row["status"] == "completed" and fraction < 0.02
    if (
        positive < 0
        or not math.isclose(row["energy_error_ev"], error, abs_tol=1e-10)
        or not math.isclose(row["energy_error_fraction"], fraction, abs_tol=1e-10)
        or measured != (row["delivery_fraction"] is not None)
        or measured
        and not math.isclose(row["delivery_fraction"], useful / supply, abs_tol=1e-10)
    ):
        raise ValueError("Inconsistent motor work")
    obs = {k: np.asarray(np.nan if v is None else v) for k, v in row.items()}
    obs.update(state=kinetic.STATES.index(row["status"]), completion=steps / n)
    score, valid, accurate = kinetic.assess(obs, duty["support"], duty["goal"])
    if (
        row["admissible"] != bool(valid)
        or row["accurate"] != bool(accurate)
        or not math.isclose(row["utility"], float(score), abs_tol=1e-10)
    ):
        raise ValueError("Inconsistent admissibility")


def compare_lock(saved, repeated):
    """Allow roundoff in strategy probabilities across platforms, never in actions."""
    if isinstance(repeated, dict):
        if not isinstance(saved, dict) or saved.keys() != repeated.keys():
            raise ValueError("Inconsistent strategy fields")
        for k in repeated:
            compare_lock(saved[k], repeated[k])
    elif isinstance(repeated, list):
        if not isinstance(saved, list) or len(saved) != len(repeated):
            raise ValueError("Inconsistent strategy lengths")
        for a, b in zip(saved, repeated, strict=True):
            compare_lock(a, b)
    elif isinstance(repeated, float):
        if not math.isclose(saved, repeated, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError("Changed strategy values")
    elif saved != repeated:
        raise ValueError("Changed strategy selection")


def check(base, root, plan):
    prior = game.read(base / "recipe.json")
    cfg = prior["plan"]
    spec = game.read(root / "recipe.json")
    if (
        cfg["version"] != plan["origin"]
        or plan["version"] != "mount-game-v1"
        or spec["plan"] != plan
        or spec["study"] != digest(Path(game.__file__))
        or spec["tooth_recipe"] != digest(base / "recipe.json")
        or spec["tooth_lock"] != digest(base / "locked.json")
    ):
        raise ValueError("Methods or prior tournament changed")
    selected = tournament.lock(base, cfg, spec["tooth_recipe"])["selected"]
    entrants = game.library(base, cfg, selected, plan["refine"])
    if spec["entrants"] != entrants or spec["baselines"] != {
        k: v["program"] for k, v in selected.items()
    }:
        raise ValueError("Changed the original candidate library")
    lock = game.read(root / "locked.json")
    suites, runs = {}, {}
    for stage in game.STAGES:
        suites[stage] = suite = game.conditions(plan, stage)
        if stage == "development":
            if spec["development"] != suite:
                raise ValueError("Changed development conditions")
            programs = [e["program"] for e in entrants]
            identity = digest(root / "recipe.json")
        else:
            file = root / (stage + ".json")
            if game.read(file) != dict(signature=digest(root / "locked.json"), suite=suite):
                raise ValueError("Unexpected test conditions or lock")
            programs = lock["programs"]
            identity = digest(file)
        rows = game.measurements(root, stage, None, programs, suite, identity, plan["block"])
        for program, results in zip(programs, rows, strict=True):
            for case, r in zip(suite["cases"], results, strict=True):
                verify_trial(r, program, case["trial"], plan["protocol"][stage], cfg["duty"])
        if stage == "development":
            expected = game.select(spec, rows)
            if any(lock[k] != expected[k] for k in ("indices", "choices", "programs")):
                raise ValueError("Different locked programs")
            compare_lock(lock, expected)
        runs[stage] = rows
    for a, b in zip(runs["evaluation"], runs["transfer"], strict=True):
        if a[0] != b[0]:
            raise ValueError("Nominal test is not reproducible")
    return cfg, spec, lock, suites, runs


def indices(groups, paired):
    """Stratify by load and quadrant. Omit the fixed nominal condition."""
    labels = sorted(set(groups))
    if labels != list(range(len(labels))):
        raise ValueError("Noncontiguous stress indices")
    ids = np.asarray([np.flatnonzero(groups == label) for label in labels])
    rng = np.random.default_rng(paired["seed"])
    return np.stack([rng.choice(g, (paired["draws"], len(g)), replace=True) for g in ids], axis=1)


def statistics(credit, passed, finished, groups, draws, weights):
    """Average a strategy over machines before allowing the challenger to respond."""
    stress = credit[1:]
    by_group = np.array([stress[groups == i].mean() for i in range(draws.shape[1])])
    nominal = float(credit[0])
    constant = weights["nominal"] * nominal
    score = constant + weights["mean"] * stress.mean() + weights["challenger"] * by_group.min()
    sampled = stress[draws].mean(2)
    replicas = dict(
        stress_pass=passed[1:][draws].mean((1, 2)),
        stress_credit=sampled.mean(1),
        worst_group=sampled.min(1),
        score=constant + weights["mean"] * sampled.mean(1) + weights["challenger"] * sampled.min(1),
    )
    point = dict(
        nominal_credit=nominal,
        stress_pass=float(passed[1:].mean()),
        stress_finish=float(finished[1:].mean()),
        stress_credit=float(stress.mean()),
        group_credit=by_group.tolist(),
        worst_group=float(by_group.min()),
        weakest_groups=np.flatnonzero(by_group == by_group.min()).tolist(),
        score=float(score),
    )
    return point, replicas


def assessment(suite, results, lock, plan):
    """Keep repeated policies on the same physical machine paired by construction."""
    groups = np.array([r["stratum"] for r in suite["cases"][1:]])
    draws = indices(groups, plan["paired"])
    values = np.asarray(
        [
            [[game.credit(r), r["admissible"], r["status"] == "completed"] for r in rows]
            for rows in results
        ],
        dtype=float,
    )
    if values.shape != (len(lock["programs"]), len(groups) + 1, 3):
        raise ValueError("Unmatched test matrix")
    policies = {k: lock["programs"].index(p) for k, p in lock["choices"].items()}
    projected = {k: values[idx] for k, idx in policies.items()}
    strategy = lock["portfolio"]
    projected["portfolio"] = np.average(
        [projected[key] for key in strategy["arms"]], axis=0, weights=strategy["weights"]
    )
    scores, replicas = {}, {}
    for name, value in projected.items():
        scores[name], replicas[name] = statistics(*value.T, groups, draws, plan["weights"])
        if name in policies:
            scores[name]["energy_index"] = policies[name]
    contrasts = {}
    for left, right in COMPARISONS:
        differences = {}
        for metric in replicas[left]:
            change = replicas[left][metric] - replicas[right][metric]
            low, high = np.quantile(change, (0.05, 0.95))
            differences[metric] = dict(
                difference=scores[left][metric] - scores[right][metric],
                p05=float(low),
                p95=float(high),
            )
        contrasts[left + "_vs_" + right] = differences
    return dict(
        conditions=len(suite["cases"]),
        stress_groups=suite["regimes"],
        counts=dict(Counter(int(i) for i in groups)),
        energy=[
            dict(program=program, nominal=rows[0], stress=work(rows[1:]))
            for program, rows in zip(lock["programs"], results, strict=True)
        ],
        policies=scores,
        contrasts=contrasts,
    )


def export(base, root, dest, names):
    """Export starts at index zero for the separate portable challenge viewer."""
    from .panel import open_pair

    spec = game.read(root / "recipe.json")
    lock = game.read(root / "locked.json")
    if spec["tooth_recipe"] != digest(base / "recipe.json"):
        raise ValueError("Different tournament")
    arena = tournament.Arena(game.read(base / "recipe.json")["plan"])
    mode = spec["plan"]["protocol"]["evaluation"]
    for name in names:
        program = lock["choices"][name]
        a, b, span, axial, reg = program
        source = dict(
            study="mount-game", policy=name, program=program, lock=digest(root / "locked.json")
        )
        folder = dest / name
        if folder.exists():
            item, _, _, _ = open_pair(folder)
            if item["source"] != source:
                raise ValueError("A different machine is already staged")
            continue
        exchange.package(
            folder,
            arena.a[a],
            arena.b[b],
            tandem.Mount(span, axial, reg),
            arena.brief,
            provenance=source,
            pitches=mode["pitches"],
            dt=mode["dt"],
        )
