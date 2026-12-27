"""Freeze one physical transmission from the language model's training trajectories."""

from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import evaluation as ev
from nanollm.rival import game

from . import study

PIN = "5f30bad3318291158a1ff84c8b5af2daa08a5b7b071552f2f74bc40dff00e039"
CONFIG = Path("configs/permanent.json")
ROOT = Path("runs/permanent")
SEAL = Path("reports/permanent-selection.json")
TRAINED = Path("reports/repair-league.json")
SEARCH = ("nominate", "adjust")
PANELS = ("test", "refine", "endurance", "challenge")
CENTERS = ("trained", "original", "rule")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed permanent design protocol")
    cfg = json.loads(CONFIG.read_bytes())
    if (cfg["training"], cfg["rivals"]) != (study.PIN, game.PIN):
        raise ValueError("Unexpected training or evaluation settings")
    return cfg


def sources():
    # Only the terminal designs and the previous challenge schedule are needed here.
    cfg = settings()
    for key, path in (("repair-league", TRAINED), ("rivals-selection", ev.SELECTION)):
        if digest(path) != cfg["inputs"][key]:
            raise ValueError(f"Changed input {key}")
    training = json.loads(TRAINED.read_bytes())
    plan = study.settings()["league"]
    builds = [game.Build(*v) for v in training["final"]]
    if (
        training["protocol"] != study.PIN
        or len(builds) != plan["lanes"]
        or len(builds) != 2 * len(game.openings())
        or training["launches"] != plan["rounds"] * plan["lanes"] * (1 + plan["children"]) * 4
        or [r["index"] for r in training["rounds"]] != list(range(plan["rounds"]))
    ):
        raise ValueError("Incomplete training run")
    earlier = json.loads(ev.SELECTION.read_bytes())
    if earlier["plan"] != game.PIN:
        raise ValueError("Unknown challenge protocol")
    return builds, ev.challenges(earlier["challenge"])


def grid(center):
    """One tolerance either side of the nominal span and axial position."""
    cfg = game.settings()

    def axis(name):
        size = cfg["tolerance"][name + "_angstrom"]
        low, high = cfg["design"][name]
        return list(
            dict.fromkeys(
                round(min(high, max(low, getattr(center, name) + step)), 6)
                for step in (0.0, -size, size)
            )
        )

    moves = [
        game.Build(center.driver, center.follower, x, y, center.clock)
        for x, y in product(axis("span"), axis("axial"))
    ]
    if moves[0] != center:
        raise ValueError("Center outside six-decimal grid")
    return moves


def draws(stage, challenge):
    cfg = settings()
    if stage == "challenge":
        return challenge
    if stage in SEARCH:
        key = cfg["selection"][stage]
        count = game.settings()["validation"]["installations"]
    elif stage in PANELS:
        key = cfg["analysis"]["test"]
        # The start-tooth draw depends on batch size. Draw the full panel before slicing.
        count = game.settings()["test"]["installations"]
    else:
        raise ValueError("Unknown stage")
    tests = game.draw(key, count=count)
    return tests if stage in SEARCH else tests[: game.settings()[stage]["installations"]]


def check_disjoint(challenge):
    used = {*game.panel("validation"), *game.panel("test")}
    for stage in (*SEARCH, "test", "challenge"):
        tests = draws(stage, challenge)
        if len(set(tests)) != len(tests) or set(tests) & used:
            raise ValueError("Repeated installation across independent stages")
        used.update(tests)


def mode(stage):
    return "validation" if stage in SEARCH else stage


def directory(root, stage):
    return root / stage if stage in SEARCH else root / "panels"


def experiment(stage, options, challenge, stamp):
    machines = list(dict.fromkeys(b for pool in options.values() for b in pool))
    groups = {k: [machines.index(b) for b in pool] for k, pool in options.items()}
    if not groups or not all(groups.values()):
        raise ValueError("Empty group")
    tests = draws(stage, challenge)
    if len(tests) != game.settings()[mode(stage)]["installations"]:
        raise ValueError("Incomplete installation panel")
    doc = dict(
        protocol=PIN,
        stage=mode(stage),
        action=stage,
        code=digest(Path(__file__)),
        evaluation=digest(Path(ev.__file__)),
        upstream=stamp,
        groups=groups,
        builds=[b.program for b in machines],
        installations=[s.vector for s in tests],
    )
    return doc, machines, tests


def first():
    end, challenge = sources()
    check_disjoint(challenge)
    start = game.openings()
    groups = dict(
        trained=end,
        first=end[: len(start)],
        original=start,
        rule=[start[settings()["selection"]["rule"]]],
    )
    return experiment("nominate", groups, challenge, settings()["inputs"])


def pick(root, spec):
    stage = spec[0]["action"]
    if stage not in SEARCH:
        raise ValueError("Selection is restricted to the two search panels")
    records, meta = ev.read(directory(root, stage), mode(stage), spec)
    group = meta["experiment"]["groups"]
    candidates = {name: [spec[1][i].program for i in keys] for name, keys in group.items()}
    grade = {
        name: [math.fsum(game.grade(row[i]) for row in records) / len(records) for i in keys]
        for name, keys in group.items()
    }
    return dict(
        panel=fingerprint(meta),
        launches=len(spec[1]) * len(records) * 4,
        groups=candidates,
        grade=grade,
        winners=ev.select(candidates, grade),
    )


def second(chosen):
    groups = {k: grid(game.Build(*chosen["winners"][k])) for k in CENTERS}
    return experiment("adjust", groups, [], fingerprint(chosen))


def selection(root):
    picked = pick(root, first())
    adjusted = pick(root, second(picked))
    return freeze(picked, adjusted)


def freeze(picked, adjusted):
    out = {**picked["winners"], **{f"{k}_adjusted": v for k, v in adjusted["winners"].items()}}
    for role in ("trained", "trained_adjusted"):
        out[role + "_intact"] = game.Build(*out[role]).intact().program
    return dict(
        protocol=PIN,
        inputs=settings()["inputs"],
        code=digest(Path(__file__)),
        nominate=picked,
        adjust=adjusted,
        deployments=out,
    )


def locked(path, sha):
    if not sha or digest(path) != sha:
        raise ValueError("Provide the published SHA-256 of the permanent selection")
    doc = json.loads(path.read_bytes())
    picked, adjusted = doc["nominate"], doc["adjust"]
    for row, spec in ((picked, first()), (adjusted, second(picked))):
        possibilities = {
            k: [spec[1][i].program for i in ids] for k, ids in spec[0]["groups"].items()
        }
        if (
            row["groups"] != possibilities
            or set(row["grade"]) != set(possibilities)
            or row["winners"] != ev.select(possibilities, row["grade"])
            or row["launches"] != len(spec[1]) * len(spec[2]) * 4
            or any(not 0 <= v <= 1 for a in row["grade"].values() for v in a)
        ):
            raise ValueError("Changed eligible candidates or winner")
    if doc != freeze(picked, adjusted):
        raise ValueError("Changes after selection")
    return doc


def panel(stage, book):
    if stage not in PANELS:
        raise ValueError("Expected a fixed evaluation")
    groups = {k: [game.Build(*v)] for k, v in book["deployments"].items()}
    return experiment(stage, groups, sources()[1], fingerprint(book))
