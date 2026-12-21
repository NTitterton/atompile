"""Numerical sensitivity and ten-turn operation of the locked tooth-study designs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from atompile.tooth import metrics, read, replay_test

from . import league, tournament
from .tooth_report import controls


def protocol(root, plan):
    recorded = read(root / "recipe.json")
    cfg = recorded["plan"]
    if (
        plan["version"] != "endurance-v1"
        or cfg["version"] != plan["origin"]
        or plan["block"] not in range(1, 49)
        or set(plan["stages"]) != {"half", "quarter", "ten_turns"}
    ):
        raise ValueError("Unsupported numerical protocol")
    base = cfg["evaluation"]
    for name, step, turns in (("half", 2, 1), ("quarter", 4, 1), ("ten_turns", 2, 10)):
        if plan["stages"][name] != dict(dt=base["dt"] / step, pitches=base["pitches"] * turns):
            raise ValueError("Sensitivity or cycle lengths changed")
    if tournament.version(cfg) != recorded:
        raise ValueError("Use the original host with the same native kernels")
    signature = digest(root / "recipe.json")
    arena = tournament.Arena({**cfg, **plan["stages"]})
    decision = tournament.lock(root, cfg, signature)
    programs = controls(arena.source, decision)
    results = read(root / "results.json")
    cases = league.challenges(cfg, "evaluation")
    if (
        results["conditions"] != cases
        or {k: v["program"] for k, v in results["results"].items()} != programs
    ):
        raise ValueError("The probe must cover all original designs and challenges")
    for refine in (False, True):
        expected = base["refine_count" if refine else "cases"]
        if sum(1 for _ in replay_test(root, arena, signature, refine)) != expected * len(programs):
            raise ValueError("Unexpected number of original measurements")
    metadata = dict(
        procedure=plan,
        original=signature,
        locked=digest(root / "locked.json"),
        tests=digest(root / "results.json"),
        source=digest(Path(__file__)),
        programs=programs,
        conditions=cases,
    )
    return arena, metadata, results


def chunks(settings, stage, key):
    plan = settings["procedure"]
    width = plan["block"]
    cases = settings["conditions"]
    move = settings["programs"][key]
    if stage not in plan["stages"] or not key.replace("_", "").isalpha():
        raise ValueError("Unexpected stage or method")
    for i in range(0, len(cases), width):
        yield f"{stage}-{key}-{i:03d}.json", [(move, c, stage, False) for c in cases[i : i + width]]


def verify(settings, stage, key, values, prior):
    if len(values) != len(settings["conditions"]):
        raise ValueError("Missing operating conditions")
    if stage == "half":
        known = prior["results"][key]["half_step"]
        if values[: len(known)] != known:
            raise ValueError("Did not reproduce the original half-step run")
    target = settings["procedure"]["stages"][stage]
    for y in values:
        if y["status"] != "unseated" and (
            y["requested_pitches"] != target["pitches"] or abs(y["dt_ps"] - target["dt"]) > 1e-10
        ):
            raise ValueError("Different integration parameters")


def compute(root, plan, dest, workers):
    if not 1 <= workers <= 16:
        raise ValueError("Choose one to sixteen workers")
    arena, settings, prior = protocol(root, plan)
    dest.mkdir(exist_ok=True, parents=True)
    recipe = dest / "recipe.json"
    tournament.save(recipe, settings)
    identity = digest(recipe)
    with ThreadPoolExecutor(workers) as pool:
        for stage in plan["stages"]:
            scores = {}
            for key in settings["programs"]:
                values = []
                for filename, work in chunks(settings, stage, key):
                    values.extend(tournament.execute(dest, filename, identity, work, pool, arena))
                verify(settings, stage, key, values, prior)
                summary = league.summarize(values)
                scores[key] = summary
                print(
                    stage,
                    key,
                    "passed",
                    summary["admissible"],
                    "finished",
                    summary["completed"],
                    "from",
                    summary["count"],
                    "credited delivery",
                    round(summary["delivered_with_pass_credit"], 4),
                    flush=True,
                )
            tournament.save(dest / (stage + ".json"), dict(identity=identity, scores=scores))
    print("Finished all resolution and endurance runs", flush=True)


def read_stage(folder, settings, stage, prior):
    identity = digest(folder / "recipe.json")
    rows = {}
    for key in settings["programs"]:
        values = []
        for filename, work in chunks(settings, stage, key):
            values.extend(metrics(folder / filename, identity, work))
        verify(settings, stage, key, values, prior)
        rows[key] = values
    expected = {k: league.summarize(records) for k, records in rows.items()}
    if read(folder / (stage + ".json")) != dict(identity=identity, scores=expected):
        raise ValueError("Numerical sensitivity scores changed")
    return rows
