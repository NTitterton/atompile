"""Test the three-site transition and fixed predictions on unused angular positions."""

from __future__ import annotations

import math
from collections import Counter

from . import tooth_path as p

t, q = p.t, p.q


def angles(index):
    return (4 * q.game.integer(index, q.SIZE) + 3) / 1024


def loss(values, pos, neg):
    if values["combined"]["misses"]:
        raise ValueError("No cost for a drawing with missed seats")
    return pos * values["positive"]["squared_ticks"] + neg * values["negative"]["squared_ticks"]


def validate(paths):
    if set(paths) != set("123"):
        raise ValueError("Three edit limits required")
    for label, report in paths.items():
        cap = int(label)
        route = report["path"]
        edits = [p.distance(a, b) for a, b in zip(route, route[1:], strict=False)]
        if (
            not route
            or route[0] != p.SOURCE
            or route[-1] != p.TARGET
            or set(route) - set(p.hybrids())
            or report["cap"] != cap
            or not edits
            or not 1 <= min(edits) <= max(edits) <= cap
        ):
            raise ValueError("Unrecognized reference path")


def routes(measured, paths):
    validate(paths)
    required = p.hybrids()
    if not set(required) <= measured.keys():
        raise ValueError("Missing intermediate drawing")
    if any(measured[k]["combined"]["misses"] for k in required):
        return dict(status="incomplete")
    costs = {k: loss(measured[k], p.PLUS, p.MINUS) for k in required}
    end = max(costs[p.SOURCE], costs[p.TARGET])
    summary = {}
    for k, row in paths.items():
        original = max(costs[w] for w in row["path"])
        best, path = p.paths(costs, int(k), p.SOURCE, p.TARGET)
        if not end <= best <= original:
            raise ValueError("Inconsistent minimax path")
        summary[k] = dict(
            original=row["path"],
            frozen_peak=original,
            frozen_rise=p.rms(original) - p.rms(end),
            best=path,
            best_peak=best,
            best_rise=p.rms(best) - p.rms(end),
        )
    a, b, c = [summary[str(k)]["best_peak"] for k in (1, 2, 3)]
    if not end == c <= b <= a:
        raise ValueError("Broken edit order")
    return dict(
        status="measured",
        success=a > end and b < a,
        routes=summary,
        costs=costs,
        endpoint_rms=[p.rms(costs[k]) for k in (p.SOURCE, p.TARGET)],
        fraction_saved=(a - b) / (a - end) if a > end else None,
    )


def regret(measured, spans):
    if any(r["combined"]["misses"] for r in measured.values()):
        return dict(status="incomplete")
    reference = sorted(w for w in measured if len(set(w)) == 1)
    if reference != ["0" * 16, "1" * 16]:
        raise ValueError("Need both measured controls")

    def rms(x):
        return math.sqrt(x / (q.SIZE * 100)) / q.cost.TICKS

    series = []
    for share in range(101):
        values = {word: loss(v, share, 100 - share) for word, v in measured.items()}
        items = {}
        for label, period, words in [("uniform", 1, reference), ("free", 16, sorted(values))]:
            selected = t.selection(spans, period, share)
            if selected not in words:
                raise ValueError("Missing submitted assignment")
            winner = min(words, key=lambda k: (values[k], k))
            best, x = values[winner], values[selected]
            items[label] = dict(
                selected=selected,
                best=winner,
                optimal=x == best,
                cost=x,
                minimum=best,
                rms=rms(x),
                regret=rms(x) - rms(best),
            )
        a, b = items["free"], items["uniform"]
        if b["cost"] <= 0:
            raise ValueError("Uniform error must be positive")
        relation = (
            "tie" if a["cost"] == b["cost"] else "free" if a["cost"] < b["cost"] else "uniform"
        )
        series.append(
            dict(share=share, **items, better=relation, change_fraction=a["rms"] / b["rms"] - 1)
        )
    return dict(
        status="measured",
        choices=series,
        favored=dict(Counter(v["better"] for v in series)),
        summary={
            k: dict(
                optimal=sum(v[k]["optimal"] for v in series),
                maximum_regret=max(v[k]["regret"] for v in series),
            )
            for k in items
        },
    )


def grade(data, words, spans, paths):
    if len(words) != 25 or sorted(data) != words or set(words) != set(data):
        raise ValueError("Wrong drawing panel")
    measured = {word: t.follow.shape(data[word]) for word in words}
    return dict(
        readings=len(measured) * q.SIZE * 2,
        missed=sum(x["combined"]["misses"] for x in measured.values()),
        measured=measured,
        primary=routes(measured, paths),
        secondary=regret(measured, spans),
    )
