"""Common unseen stresses for the larger tooth library and its matched controls."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import mount_game as game
from . import mount_report, speed, speed_search, tournament


def suite(plan, bounds):
    if (
        plan["version"] != "speed-holdout-v1"
        or plan["pitch"] != sorted(set(plan["pitch"]))
        or len(set(plan["load"])) != 3
        or not plan["pitch"][0] <= plan["fast_limit_ps"] < plan["pitch"][-1]
    ):
        raise ValueError("Unexpected speed grid")
    rng = np.random.default_rng(plan["seed"])
    groups = []
    trials = [dict(index=0, stratum=-1, trial=dict(start=7))]
    for i, (pitch, load) in enumerate(product(plan["pitch"], plan["load"])):
        groups.append(dict(pitch_ps=pitch, load_pn_nm=load))
        starts = np.concatenate([rng.permutation(8), rng.permutation(8)])
        cold = 4 * np.arange(4) + rng.integers(4, size=4)
        for j, start in enumerate(starts):
            trials.append(
                dict(
                    index=len(trials),
                    stratum=i,
                    trial=dict(
                        start=int(start),
                        pitch_ps=pitch,
                        load_pn_nm=load,
                        cold=j in cold,
                        span_delta=round(float(rng.uniform(-bounds["span"], bounds["span"])), 6),
                        axial_delta=round(float(rng.uniform(-bounds["axial"], bounds["axial"])), 6),
                        scale=round(
                            float(rng.uniform(1 - bounds["scale"], 1 + bounds["scale"])), 6
                        ),
                    ),
                )
            )
    repeated = [trials[0]] + [r for r in trials[1:] if (r["index"] - 1) % 16 < 4]
    prolonged = [trials[0]] + [r for r in trials[1:] if (r["index"] - 1) % 16 < 2]
    return dict(groups=groups, confirm=trials, refine=repeated, long=prolonged)


def choices(env, ranking, selected):
    candidate = selected["expanded"]["program"]
    old = env.convert(env.cfg["anchor"])
    # Survey ties use the lexicographically first program.
    best = min(ranking, key=lambda r: (-r["credit"], r["program"]))
    out = {arm: row["program"] for arm, row in selected.items()}
    out.update(
        anchor=old,
        prior=env.convert(env.cfg["prior"]),
        survey=best["program"],
        intact=[0, 0, *candidate[2:]],
        new_mount=[*old[:2], *candidate[2:]],
        new_rows=[*candidate[:2], *old[2:]],
    )
    if any(not speed_search.legal(p, env.codes, env.cfg["limits"]) for p in out.values()):
        raise ValueError("Illegal locked program")
    return out


def protocol(base, study, search, plan, *, verify=False):
    seed = game.read(base / "search" / "recipe.json")
    spec = game.read(base / "survey" / "recipe.json")
    lock = game.read(base / "search" / "locked.json")
    ranking = game.read(base / "survey" / "ranking.json")
    tests = base / "test" / "recipe.json"
    env = speed.FullArena(dict(study, **plan["protocol"]))
    if (
        seed["study"] != study
        or seed["plan"] != search
        or seed["script"] != digest(Path(speed_search.__file__))
        or seed["shapes"] != digest(Path(speed.__file__))
        or spec["script"] != seed["shapes"]
        or spec["environment"]["plan"] != study
        or not speed.compatible(env.archive(), seed["geometry"])
        or not speed.compatible(env.archive(), spec["catalog"])
        or lock["recipe"] != digest(base / "search" / "recipe.json")
        or ranking["recipe"] != digest(base / "survey" / "recipe.json")
        or list(lock["chosen"]) != search["arms"]
        or any(
            lock["chosen"][arm] != game.read(base / "search" / arm / "selection.json")["ranking"][0]
            for arm in search["arms"]
        )
        or any(
            set(plan["load"]) & set(cfg["load"]) or plan["seed"] == cfg["seed"]
            for cfg in (
                study["survey"],
                search["training"],
                search["qualification"],
                search["selection"],
            )
        )
        or plan["contrasts"][0] != ["expanded", "anchor"]
        or set(plan["protocol"]) != {"confirm", "refine", "long"}
    ):
        raise ValueError("Mismatched searches, choices or holdout")
    version = tournament.version(env.cfg)
    if verify:
        bound = game.read(tests)["version"]
        for name in ("_trajectory.so", "_contact.so"):
            version["source"][name] = bound["source"][name]
        version["numpy"] = bound["numpy"]
    description = dict(
        version=version,
        cfg=env.cfg,
        plan=plan,
        script=digest(Path(__file__)),
        population=seed["script"],
        geometry=seed["shapes"],
        measure=digest(Path(game.__file__)),
        lock_sha256=digest(base / "search" / "locked.json"),
        ranking_sha256=digest(base / "survey" / "ranking.json"),
        choices=choices(env, ranking["scores"], lock["chosen"]),
        suites=suite(plan, study["variation"]),
    )
    if not verify:
        tests.parent.mkdir(exist_ok=True)
    speed.check(tests, description, verify=verify)
    return env, description, digest(tests)


def run(base, study, search, plan, workers, *, verify=False):
    env, desc, identity = protocol(base, study, search, plan, verify=verify)
    results = {}
    for name, mode in plan["protocol"].items():
        selection = list(desc["choices"]) if name == "confirm" else plan["subset"]
        chosen = {n: tuple(desc["choices"][n]) for n in selection}
        unique = list(dict.fromkeys(chosen.values()))
        cases = desc["suites"][name]
        data = game.measurements(
            base / "test",
            name,
            env,
            unique,
            dict(cases=cases),
            identity,
            plan["block"],
            workers=None if verify else workers,
        )
        indexed = dict(zip(unique, data, strict=True))
        for move, rows in indexed.items():
            for case, row in zip(cases, rows, strict=True):
                mount_report.verify_trial(row, move, case["trial"], mode, env.cfg["duty"])
        results[name] = {k: indexed[p] for k, p in chosen.items()}
    return desc, identity, results
