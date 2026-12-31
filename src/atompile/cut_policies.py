"""Prespecified cut exchanges, with exact uniform search and an attainable upper bound.

Only integer spring estimates and locked probability forecasts enter a player.
The comparison procedures consume observations only after those forecasts are fixed.
"""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from functools import partial

FORECASTERS = ("base", "soft-band", "logistic", "supervised", "fixed", "league")
RANKINGS = ("prior", "league", "springs")
FROZEN = tuple(k + "-static" for k in FORECASTERS)
UPDATED = tuple(k + "-feedback" for k in FORECASTERS)
PLAYERS = (*FROZEN, *UPDATED, *("rank-" + k for k in RANKINGS), "smallest-peak")
PRIMARY = ("league-feedback", "league-static")
UNIT = 100_000_000_000
MULTIPLE = 12


def keys(board, group):
    return sorted(k for k, r in board["gears"].items() if r["group"] == group)


def paths(board, route, weight=1):
    """Yield all maximal paths and reciprocal probabilities for uniform legal moves."""
    if len(route) <= board["swaps"]:
        options = [v for v in board["gears"][route[-1]]["neighbors"] if v not in route]
        if options:
            for name in options:
                yield from paths(board, route + (name,), weight * len(options))
            return
    yield route, weight


def plan(board):
    result = {}
    for g in board["mass_mDa"]:
        rows = keys(board, g)
        trapped = []
        count = 0
        reach = []
        for k in rows:
            visited = set()
            for route, _ in paths(board, (k,)):
                count += 1
                visited.update(route)
                if len(route) <= board["swaps"]:
                    trapped.append(list(route))
            reach.append(len(visited))
        result[g] = dict(
            wheels=len(rows),
            edges=sum(len(board["gears"][k]["neighbors"]) for k in rows) // 2,
            components=list(map(len, board["components"][g])),
            paths=count,
            trapped=trapped,
            reachable=[min(reach), max(reach)],
        )
    return result


def units(values):
    if (
        type(values) is not list
        or len(values) != 8
        or any(
            type(v) not in (float, int)
            or not math.isfinite(v)
            or not 0 <= v <= 1
            or abs(v - round(v * UNIT) / UNIT) > 1e-15
            for v in values
        )
    ):
        raise ValueError("Expected eight probabilities at eleven decimal places")
    return [round(v * UNIT) for v in values]


def forecasts(board, decision, ranks):
    names = sorted(board["gears"])
    if decision["names"] != names or decision["signs"] != board["labels"]:
        raise ValueError("Wrong forecast order or sign")
    scores = {}
    for k in FORECASTERS:
        scores[k] = {
            name: units(row) for name, row in zip(names, decision["probabilities"][k], strict=True)
        }
    menus = {}
    for k in RANKINGS:
        idx = {}
        for group in board["mass_mDa"]:
            line = ranks[group][k]["order"]
            group_names = [n for n in line if n in board["gears"]]
            if sorted(group_names) != keys(board, group):
                raise ValueError("Incomplete gear ranking")
            idx.update({n: i for i, n in enumerate(group_names)})
        menus[k] = idx
    return dict(unit=UNIT, matrix=scores, ranks=menus)


def margins(x):
    """Positive inside the supported twist band, in integer microdegrees."""
    return [min(v - 20000, 40000 - v) for v in x]


def adjusted(values, candidate, history):
    """Treat each sign prediction as one prior trial, then transfer comparable signs."""
    target = margins(candidate["estimate_udeg"])
    trials = [(margins(r["estimate_udeg"]), r["passes"]) for r in history]
    if len(trials) > 3 or len(values) != 8 or len(target) != 8:
        raise ValueError("Wrong observation width or exchange count")
    total = 0
    for i, (prior, margin) in enumerate(zip(values, target, strict=True)):
        positive = sum(y[i] == "1" and old[i] <= margin for old, y in trials)
        negative = sum(y[i] == "0" and old[i] >= margin for old, y in trials)
        denominator = 1 + positive + negative
        total += (prior + positive * UNIT) * (MULTIPLE // denominator)
    return total


def choose(tables, player, observation):
    """The policy sees the current neighborhood and this episode's feedback only."""
    if player not in PLAYERS or observation["terminal"] or not observation["actions"]:
        raise ValueError("Choose a policy and a live observation")
    feedback = player in UPDATED

    def order(action):
        name = action["gear"]
        if player == "smallest-peak":
            return max(action["estimate_udeg"]), name
        if player.startswith("rank-"):
            return tables["ranks"][player[5:]][name], name
        values = tables["matrix"][player.rsplit("-", 1)[0]][name]
        return -adjusted(values, action, observation["history"] if feedback else []), name

    return min(observation["actions"], key=order)["gear"]


def fractions(x):
    return [x.numerator, x.denominator]


def exact(board, counts, start):
    """Equal probability per available move. Maximal paths are not equiprobable."""
    terms = Counter()
    for route, den in paths(board, (start,)):
        terms[den, max(counts[k] for k in route)] += 1
    law = [Fraction() for _ in range(9)]
    for (den, score), n in terms.items():
        law[score] += Fraction(n, den)
    if sum(law) != 1:
        raise ValueError("Missing exchange branches")
    return dict(
        paths=sum(terms.values()),
        best=max(i for i, v in enumerate(law) if v),
        expectation=fractions(sum(i * v for i, v in enumerate(law))),
        complete=fractions(law[8]),
        distribution=[fractions(x) for x in law],
    )


def reference(board, counts, scope):
    out = [exact(board, counts, k) for k in scope]
    return dict(
        paths=sum(x["paths"] for x in out),
        best=sum(x["best"] for x in out),
        can_improve=sum(x["best"] > counts[k] for k, x in zip(scope, out, strict=True)),
        can_complete=sum(x["best"] == 8 for x in out),
        expected_sum=fractions(sum(Fraction(*x["expectation"]) for x in out)),
        expected_complete=fractions(sum(Fraction(*x["complete"]) for x in out)),
        by_start=dict(zip(scope, out, strict=True)),
    )


def paired(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Mismatched starting wheels")
    diff = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        gain=sum(diff),
        starts=len(diff),
        mean=fractions(Fraction(sum(diff), len(diff))),
        wins=sum(x > 0 for x in diff),
        ties=diff.count(0),
        losses=sum(x < 0 for x in diff),
    )


def compare(game, board, answers, tables, *, reverse=False):
    """An exhaustive population comparison. Never treat shared wheels as independent."""
    if set(answers) != set(board["gears"]):
        raise ValueError("Missing or extra signed wheel")
    counts = {k: game.bits(v).count("1") for k, v in answers.items()}
    groups = {}
    routes = {}
    players = PLAYERS[::-1] if reverse else PLAYERS
    order = sorted(board["gears"], reverse=reverse)
    for name in players:
        actor = partial(choose, tables, name)
        raw = game.transfer.lines(game.play(board, answers, k, actor) for k in order)
        played = game.responses(board, raw)
        score = game.score(board, answers, raw)
        routes[name] = {k: v[1:] for k, v in played.items()}
        for g, r in score.items():
            groups.setdefault(g, dict(players={}))["players"][name] = r
    for g, row in groups.items():
        starts = keys(board, g)
        ref = reference(board, counts, starts)
        totals = {
            name: [max([counts[k]] + [counts[v] for v in routes[name][k]]) for k in starts]
            for name in PLAYERS
        }
        for name, marks in totals.items():
            if sum(marks) != row["players"][name]["best"] or any(
                v > ref["by_start"][k]["best"] for k, v in zip(starts, marks, strict=True)
            ):
                raise ValueError(
                    "Score exceeds reachable limit or differs from the external grader"
                )
        row["reference"] = ref
        row["feedback"] = {
            k: paired(totals[k + "-feedback"], totals[k + "-static"]) for k in FORECASTERS
        }
        row["model"] = paired(totals["league-feedback"], totals["logistic-feedback"])
        row["training"] = paired(totals["league-feedback"], totals["supervised-feedback"])
        row["opponent"] = paired(totals["league-feedback"], totals["fixed-feedback"])
        row["regions"] = [
            dict(
                first=part[0],
                wheels=len(part),
                feedback=paired(*[[totals[k][starts.index(n)] for n in part] for k in PRIMARY]),
            )
            for part in board["components"][g]
        ]
    main = groups["four"]["feedback"]["league"]
    return dict(primary=main, improved=main["gain"] > 0, groups=groups), routes
