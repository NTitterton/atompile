"""Fresh duty points and a crossed comparison of mounts and edits after the stress game."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import mount_game as game
from . import mount_report, tournament

STAGES = ("confirm", "refine", "long")


def programs(choices):
    first, prior = choices["mix1"], choices["trim_league"]
    selected = {k: choices[k] for k in ("mix1", "trim_league", "trim_random", "pure")}
    selected.update(
        candidate_intact=[0, 0, *first[2:]],
        prior_intact=[0, 0, *prior[2:]],
        prior_cuts_new_mount=[*prior[:2], *first[2:]],
        new_cuts_prior_mount=[*first[:2], *prior[2:]],
    )
    if (
        first != [28, 59, 79.75, 6, 0]
        or prior != [5, 59, 80.5, -6, 10]
        or len(set(map(tuple, selected.values()))) != 8
    ):
        raise ValueError("Unexpected or repeated programs")
    return selected


def suite(plan):
    rng = np.random.default_rng(plan["seed"])
    periods = plan["pitch"] * plan["repeats"]
    if (
        len(periods) != 16
        or len(set(plan["pitch"])) != 4
        or len(set(plan["load"])) != 3
        or list(plan["protocol"]) != list(STAGES)
    ):
        raise ValueError("Unexpected confirmation grid")
    bounds = plan["variation"]
    trials = [dict(index=0, stratum=-1, trial=dict(start=7))]
    groups = []
    for k, (load, s, t) in enumerate(itertools.product(plan["load"], (-1, 1), (-1, 1))):
        groups.append(dict(load=load, span_sign=s, axial_sign=t))
        starts = rng.permutation(list(range(8)) * 2)
        # Four repeats. Every fourth case in expectation is cold, with one cold per block.
        cold = rng.integers(0, 4, 4)
        for j, period in enumerate(periods):
            trial = dict(
                start=int(starts[j]),
                load_pn_nm=load,
                pitch_ps=period,
                cold=j % 4 == int(cold[j // 4]),
                span_delta=s * round(float(rng.uniform(0, bounds["span"])), 6),
                axial_delta=t * round(float(rng.uniform(0, bounds["axial"])), 6),
                scale=round(float(rng.uniform(1 - bounds["scale"], 1 + bounds["scale"])), 6),
            )
            trials.append(dict(index=len(trials), stratum=k, trial=trial))
    repeat = trials[:1] + [r for r in trials[1:] if (r["index"] - 1) % 16 < 4]
    return dict(regimes=groups, confirm=trials, refine=repeat, long=repeat)


def protocol(base, earlier, plan, *, native=False):
    seed = game.read(base / "recipe.json")
    initial = game.read(earlier / "recipe.json")
    lock = game.read(earlier / "locked.json")
    previous = initial["plan"]
    old = previous["protocol"]
    if (
        plan["version"] != "confirmation-v1"
        or previous["version"] != plan["origin"]
        or initial["tooth_recipe"] != digest(base / "recipe.json")
        or initial["tooth_lock"] != digest(base / "locked.json")
        or initial["study"] != digest(Path(game.__file__))
        or (native and tournament.version(seed["plan"]) != seed)
        or any(
            plan["seed"] == row["seed"]
            or set(row["load"]) & set(plan["load"])
            or set(row["pitch"]) & set(plan["pitch"])
            for row in old.values()
        )
        or plan["variation"] != previous["variation"]
        or plan["contrasts"][0] != ["mix1", "trim_league"]
        or not 1 <= plan["block"] <= 16
    ):
        raise ValueError("Changed experiment, overlapping exposures or wrong simulator")
    variants = programs(lock["choices"])
    subset = plan["subset"]
    if (
        len(set(subset)) != 4
        or set(subset) - variants.keys()
        or not {"mix1", "trim_league"} <= set(subset)
    ):
        raise ValueError("Invalid reduced panel")
    for s in ("evaluation", "transfer"):
        if game.read(earlier / (s + ".json"))["signature"] != digest(earlier / "locked.json"):
            raise ValueError("Missing previous game outcome")
    return dict(
        plan=plan,
        choices=variants,
        suites=suite(plan),
        prior_recipe=initial["tooth_recipe"],
        prior_game=digest(earlier / "recipe.json"),
        prior_game_lock=digest(earlier / "locked.json"),
        producer=digest(Path(__file__)),
        cfg={**seed["plan"], **plan["protocol"]},
    )


def run(base, earlier, plan, out, *, workers=None):
    desc = protocol(base, earlier, plan, native=workers is not None)
    path = out / "recipe.json"
    if workers is None and not path.exists():
        raise ValueError("Missing confirmation protocol")
    tournament.save(path, desc)
    arena = tournament.Arena(desc["cfg"]) if workers is not None else None
    scores = {}
    for stage in STAGES:
        names = list(desc["choices"]) if stage == "confirm" else plan["subset"]
        programs_here = [desc["choices"][k] for k in names]
        cases = desc["suites"][stage]
        raw = game.measurements(
            out,
            stage,
            arena,
            programs_here,
            dict(cases=cases),
            digest(path),
            plan["block"],
            workers=workers,
        )
        scores[stage] = dict(zip(names, raw, strict=True))
        for k, rows in scores[stage].items():
            for req, r in zip(cases, rows, strict=True):
                mount_report.verify_trial(
                    r,
                    desc["choices"][k],
                    req["trial"],
                    plan["protocol"][stage],
                    desc["cfg"]["duty"],
                )
                game.credit(r)
    return desc, scores
