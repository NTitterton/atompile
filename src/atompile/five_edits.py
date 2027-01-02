"""Carry the one five-edit simplification through the three-grid drive test."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from . import restore_symmetry as screen
from . import third_grid as grid
from .fetch import digest

d, loads = grid.d, grid.loads
CFG = Path("configs/five-edits.json")
PIN = "6e64bad2c3ad3590864b3a97c2f6d34c276cfe463ee842dca3a0fc7b614422b6"
PLAN = Path("reports/five-edits-plan.json")
OUT = Path("reports/five-edits.json")
RAW = d.archive(OUT)
FIVE = "1010000000010101"
SIX = "1010100000010101"
REF = grid.REF
CONTROLS = {"parent": SIX, "uniform": REF}
VERSION = "five-edits-1"
ORDER = grid.ORDER
WORDS = [REF, SIX, FIVE]
N = grid.N


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different five-edit protocol")
    cfg = json.loads(CFG.read_bytes())
    grid.settings()
    if (
        cfg["version"] != VERSION
        or [cfg[k] for k in ["uniform", "parent", "proposal"]] != WORDS
        or cfg["order"] != list(ORDER)
        or cfg["loads_pN_nm"] != list(loads.LOADS)
        or cfg["starts"] != N
        or cfg["launches_per_order"] != len(jobs())
        or [i for i, (a, b) in enumerate(zip(SIX, FIVE, strict=True)) if a != b]
        != [cfg["restored_site"]]
        or FIVE[cfg["restored_site"]] != REF[cfg["restored_site"]]
    ):
        raise ValueError("Wrong drawing or fixture")
    for path, pin in cfg["sources"].items():
        if Path(path).is_symlink() or digest(Path(path)) != pin:
            raise ValueError("Changed source " + path)
    return cfg


def jobs():
    return [(FIVE, i, j, dt) for i, j, dt in product(range(N), loads.STEPS, ORDER)]


def indices(mask):
    if type(mask) is not str or len(mask) != N // 4 or set(mask) - set("0123456789abcdef"):
        raise ValueError("Use the complete start mask")
    value = int(mask, 16)
    return {i for i in range(N) if value >> i & 1}


def selection(pins):
    source = screen.replay(pins[str(screen.RESULT)])["results"]
    arm = source["groups"]["league"]
    plan = d.read(grid.PLAN, pins[str(grid.PLAN)])
    if (
        arm["full"] != SIX
        or arm["chosen"] is not None
        or arm["count_only"] != [FIVE]
        or arm["best"] != FIVE
        or plan["entries"]["league"]["drawing"] != SIX
        or not {REF, SIX} <= set(plan["drawings"])
        or FIVE in plan["drawings"]
    ):
        raise ValueError("Different starting wheel or earlier candidate")
    scores = {w: source["scores"][w] for w in WORDS}
    effects = screen.change(scores[SIX], scores[FIVE])
    if (
        effects["gain"] != 8
        or effects["loss"] != 6
        or effects["credit"] <= 0
        or any(len(indices(x["mask"])) != x["robust"] for x in scores.values())
    ):
        raise ValueError("Changed screening result")
    return scores


def match(first, second):
    return dict(
        gained=sorted(second - first),
        lost=sorted(first - second),
        common=len(first & second),
        retained=first <= second,
    )


def follow(screened, early, final):
    """Separate a persistent trade of starts from unrelated changes in the total."""
    result = dict(screen=match(*screened), ten=match(*early), fifteen=match(*final))
    for k in ("gained", "lost"):
        result[k] = dict(
            also_ten=sorted(set(result["screen"][k]) & set(result["ten"][k])),
            also_fifteen=sorted(set(result["screen"][k]) & set(result["fifteen"][k])),
            all_three=sorted(
                set.intersection(*(set(result[a][k]) for a in ("screen", "ten", "fifteen")))
            ),
        )
    return result


def band(values):
    required = set(jobs())
    if set(values) != required:
        raise ValueError("Missing, extra or relabeled launches")
    return [
        {h: {k: values[FIVE, i, j, h] for i, k in enumerate(loads.CODE)} for h in ORDER}
        for j in loads.STEPS
    ]


def original(board):
    return [{p: b[p] for p in loads.PANELS} for b in board]


def compare(parent, panels, counts, scores):
    a, b = parent, FIVE
    old = loads.compare(original(panels[a]), original(panels[b]))
    change = {p: len(counts[b][1][p]) - len(counts[a][1][p]) for p in loads.PANELS}
    rule = grid.two.success(old, change)
    comparison = grid.compare(rule["both"], panels[a], panels[b], counts[a], counts[b])
    trade = follow(
        [indices(scores[w]["mask"]) for w in (a, b)],
        [indices(loads.mask(loads.robust(original(panels[w])))) for w in (a, b)],
        [indices(counts[w][0]["complete"]) for w in (a, b)],
    )
    if any(trade["fifteen"][k] != comparison[k] for k in ("gained", "lost", "common")):
        raise ValueError("Start mapping changed")
    return dict(**comparison, earlier=rule, matched_work=old["matched_work"], starts=trade)


def grade(scores, controls, values):
    if set(controls) != {REF, SIX} or set(scores) != set(WORDS):
        raise ValueError("Keep the same parent and Uniform control")
    panels = {**controls, FIVE: band(values)}
    counts = {w: grid.coverage(grid.passed(p)) for w, p in panels.items()}
    comparisons = {k: compare(w, panels, counts, scores) for k, w in CONTROLS.items()}
    return dict(
        counts={w: counts[w][0] for w in WORDS},
        comparisons=comparisons,
        primary=comparisons["parent"]["qualifies"],
        secondary=comparisons["uniform"]["qualifies"],
    )
