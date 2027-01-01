"""Freeze test schedules before looking at the new signed force measurements."""

from __future__ import annotations

import json
import math
from collections import Counter
from functools import cache
from pathlib import Path

from . import sign_choices as c
from .fetch import digest

p = c.p
PIN = "26c8012d55879a0c05a834ef4599bd62e7b464191a97874755f6a1d954ea3496"
CONFIG = Path("configs/first-miss.json")
ORDERS = Path("reports/miss-orders.json")
REPORT = Path("reports/first-miss.json")
ALL = tuple(range(8))
FULL = (1 << 8) - 1
TRAINED = (*p.STAGES, *(f"{t}-{k}" for t in p.STAGES for k in p.SEEDS))
FORECASTS = (*TRAINED, "base", "logistic", "soft-band", "in-band", "majority-frequency")
STATIC = ("history-signs", "history-ranks", "cuts-signs", "cuts-ranks")
METHODS = (*FORECASTS, *("inspect-" + m for m in TRAINED), "canonical", "margin", *STATIC)


def checked(path, pin, limit=4_000_000):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > limit
        or not pin
        or digest(path) != pin
    ):
        raise ValueError(f"Missing or changed input {path.name}")
    return json.loads(path.read_bytes())


def settings():
    cfg = checked(CONFIG, PIN, 8192)
    order = cfg["schedule"]
    if (
        cfg["primary"]["drawings"] != p.TEST
        or list(p.FRESH.values()) != cfg["primary"]["cuts"]
        or list(p.LABELS) != order["signs"]
        or order["band_udeg"] != [20_000, 40_000]
        or order["training"] != [p.N, p.COUNTS[-1]]
        or len(set(METHODS)) != 35
        or set(cfg["sources"]) != {str(x) for x in (p.PLAN, p.PRED, p.RAW)}
    ):
        raise ValueError("Different test panel or schedule")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed forecast study")
    return cfg


def order(x):
    if (
        not isinstance(x, (list, tuple))
        or len(x) != 8
        or any(type(v) is not int for v in x)
        or set(x) != set(ALL)
    ):
        raise ValueError("Test each direction exactly once")
    return list(x)


def mask(row):
    if len(row) != 8 or any(type(v) is not int or v not in (0, 1) for v in row):
        raise ValueError("Expected eight binary answers")
    return sum(v << i for i, v in enumerate(row))


def fit(labels):
    """Best common order in 256 states. A row reaches a prefix iff every test so far passed."""
    if not labels:
        raise ValueError("Need historical examples")
    panels = Counter(map(mask, labels))

    @cache
    def solve(prefix):
        if prefix == FULL:
            return 0, ()
        count = sum(n for ok, n in panels.items() if ok & prefix == prefix)
        options = []
        for i in ALL:
            bit = 1 << i
            if not prefix & bit:
                cost, suffix = solve(prefix | bit)
                options.append((count + cost, (i, *suffix)))
        return min(options)

    total, best = solve(0)
    return dict(rows=len(labels), tests=total, order=list(best))


def margin(row):
    angles = row["inputs"]["estimate_udeg"]
    if len(angles) != 8 or any(type(v) is not int or not 1000 <= v < 100_000 for v in angles):
        raise ValueError("Need integer microdegree estimates")
    return sorted(ALL, key=lambda i: min(angles[i] - 20000, 40000 - angles[i]))


def by_rank(row, ranks):
    indices = margin(row)
    return [indices[i] for i in order(ranks)]


def learn(training):
    subsets = {"history": training, "cuts": [r for r in training if r["source"] == "four-cuts"]}
    if [len(rows) for rows in subsets.values()] != [88, 11]:
        raise ValueError("Changed historical examples")
    rules = {}
    for k, rows in subsets.items():
        rules[k + "-signs"] = fit([r["targets"] for r in rows])
        rules[k + "-ranks"] = fit([[r["targets"][i] for i in margin(r)] for r in rows])
    return rules


def ranked(values, inspector):
    if (
        len(values) != 8
        or any(
            type(x) not in (int, float) or not 0 <= x <= 1 or not math.isfinite(x) for x in values
        )
        or (inspector and abs(sum(values) - 1) > 1e-9)
    ):
        raise ValueError("Invalid prediction")
    return sorted(ALL, key=values.__getitem__, reverse=inspector)


def schedules(rows, decisions, rules):
    names = [r["name"] for r in rows]
    probabilities = decisions["probabilities"]
    weights = decisions["inspection"]
    if (
        not rows
        or len(set(names)) != len(rows)
        or any("targets" in r or r["inputs"]["nominal_pN_nm"] != 1070 for r in rows)
        or decisions["names"] != names
        or decisions["signs"] != list(p.LABELS)
        or set(probabilities) != set(FORECASTS)
        or set(weights) != set(TRAINED)
        or set(rules) != set(STATIC)
        or any(len(v) != len(rows) for v in (*probabilities.values(), *weights.values()))
    ):
        raise ValueError("Mismatched forecasts, panel or load signs")
    orders = {k: [ranked(x, False) for x in prob] for k, prob in probabilities.items()}
    orders.update({"inspect-" + k: [ranked(x, True) for x in w] for k, w in weights.items()})
    orders["canonical"] = [list(ALL) for _ in rows]
    orders["margin"] = [margin(r) for r in rows]
    for k, rule in rules.items():
        indices = order(rule["order"])
        orders[k] = [by_rank(r, indices) if k.endswith("-ranks") else indices for r in rows]
    if set(orders) != set(METHODS):
        raise ValueError("Missing schedule")
    return orders


def describe(rows, orders):
    # All of these counts are available before grading.
    base = orders["margin"]
    comparisons = {}
    for k, block in orders.items():
        comparisons[k] = dict(
            distinct=len({tuple(order(row)) for row in block}),
            different=sum(a != b for a, b in zip(block, base, strict=True)),
            different_first=sum(a[0] != b[0] for a, b in zip(block, base, strict=True)),
        )
    return dict(
        names=[r["name"] for r in rows],
        carbon_sha256=[r["carbon_sha256"] for r in rows],
        signs=list(p.LABELS),
        comparisons=comparisons,
        orders=orders,
    )


def source():
    return {**c.source(), __name__: digest(Path(__file__))}


def primary():
    cfg = settings()
    pins = cfg["sources"]
    plan, picks = pins[str(p.PLAN)], pins[str(p.PRED)]
    board, _ = c.verify(plan, picks)
    rows = board["evaluation"]
    if (
        len({r["carbon_sha256"] for r in rows}) != p.TEST
        or Counter(r["group"] for r in rows) != p.FRESH
    ):
        raise ValueError("Wrong primary drawings")
    rules = learn(board["training"])
    vote = checked(p.PRED, picks)["decisions"]
    orders = schedules(rows, vote, rules)
    return board, dict(
        version="miss-orders-1",
        protocol=PIN,
        code=source(),
        inputs=pins,
        history=rules,
        **describe(rows, orders),
    )


def locked(pin):
    receipt = checked(ORDERS, pin)
    board, rebuilt = primary()
    if p.encode(receipt) != p.encode(rebuilt):
        raise ValueError("Changed primary schedule")
    return board, receipt
