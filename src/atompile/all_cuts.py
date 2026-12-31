"""Rank the fixed Move 42 removals and compare search at matched physical budgets."""

from __future__ import annotations

import math
from collections import Counter

from . import cut_deletions as methods
from . import cut_load_test as score

rule = score.trial
PIN = "0758b2cfe4a2089c50137323eeda98af48c2ffae0aa3bf3356256d4a7d75bb70"
COUNTS = {"one": 6, "two": 38, "three": 80, "four": 83}
BUDGETS = (1, 2, 4, 8, 16, 32)
PLAYERS = (*rule.PLAYERS, *sorted(methods.TRAINED))


def name(group, paths):
    if (
        group not in COUNTS
        or len(paths) != rule.GROUPS[group][0]
        or any(type(i) is not int or not 0 <= i < rule.COUNT for i in paths)
        or list(paths) != sorted(set(paths))
    ):
        raise ValueError("Expected distinct chain numbers in physical order")
    return group + "-" + "-".join(f"{i:02d}" for i in paths)


def ranking(rows, values):
    if not rows:
        raise ValueError("No eligible wheels")
    scores = {
        k: r["margin"] if values is None else rule.combined(values, r["paths"])
        for k, r in rows.items()
    }
    if not all(type(v) is int for v in scores.values()):
        raise ValueError("Missing forecast")
    order = sorted(rows, key=lambda key: (-scores[key], tuple(rows[key]["paths"])))
    return dict(order=order, scores=[scores[k] for k in order])


def prepare(panel, choices):
    scores, seeds = methods.combine(panel["features"], choices["raw"]["logits"])
    if {k: v.tolist() for k, v in scores.items()} != choices["scores"]:
        raise ValueError("Different removal scores")
    values = dict(**scores, **seeds, springs=None)
    if set(values) != set(PLAYERS):
        raise ValueError("Unknown ranker")
    jobs = {}
    rankings = {}
    for group, n in COUNTS.items():
        items = [r for r in panel["drawings"][group] if r["status"] == "eligible"]
        rows = {name(group, r["paths"]): r for r in items}
        if len(rows) != n or len(items) != n:
            raise ValueError("Different eligible set")
        for k, r in sorted(rows.items()):
            jobs[k] = dict(
                group=group,
                paths=r["paths"],
                carbon_sha256=r["carbon_sha256"],
                nominated=k in choices["jobs"],
            )
        rank = {}
        for player in PLAYERS:
            line = ranking(rows, values[player])
            top = line["order"][0]
            source = "predictions" if player in rule.PLAYERS else "individual"
            sealed = choices[source][group][player]
            if sealed != dict(
                paths=rows[top]["paths"],
                score=line["scores"][0],
                ties=line["scores"].count(line["scores"][0]),
                carbon_sha256=rows[top]["carbon_sha256"],
            ):
                raise ValueError("Changed first choice")
            rank[player] = line
        rankings[group] = rank
    prior = methods.nominated(panel, choices["predictions"])
    if (
        choices["jobs"] != prior
        or len(prior) != 11
        or not set(prior).issubset(jobs)
        or len({r["carbon_sha256"] for r in jobs.values()}) != sum(COUNTS.values())
    ):
        raise ValueError("Duplicate drawing or different nominations")
    return dict(jobs=jobs, ranks=rankings)


def uniform(counts, budget):
    """Exact finite population distribution before rounding the two expectations."""
    if not counts or any(type(x) is not int or not 0 <= x <= 8 for x in counts):
        raise ValueError("Invalid signed counts")
    if type(budget) is not int or not 1 <= budget <= len(counts):
        raise ValueError("Need a feasible search budget")
    total = math.comb(len(counts), budget)
    at_least = [total - math.comb(sum(x < s for x in counts), budget) for s in range(1, 9)]
    return dict(
        draws=total,
        any_solution=at_least[-1],
        probability=at_least[-1] / total,
        expected_best=sum(at_least) / total,
        at_least=at_least,
    )


def curve(order, prior, counts, budgets):
    if (
        len(order) != len(counts)
        or len(prior) != len(counts)
        or set(order) != set(counts)
        or set(prior) != set(counts)
    ):
        raise ValueError("Need every eligible wheel once")
    trial = [counts[k] for k in order]
    if not trial or not all(type(x) is int and 0 <= x <= 8 for x in trial):
        raise ValueError("Invalid signed counts")
    if any(type(b) is not int or not 1 <= b <= len(trial) for b in budgets):
        raise ValueError("Impossible budget")
    return dict(
        first=trial[0],
        first_complete=trial.index(8) + 1 if 8 in trial else None,
        first_best=trial.index(max(trial)) + 1,
        changed_vs_prior=sum(a != b for a, b in zip(order, prior, strict=True)),
        budget={
            str(b): dict(
                best=max(trial[:b]),
                complete=trial[:b].count(8),
                different_from_prior=len(set(order[:b]) - set(prior[:b])),
            )
            for b in budgets
        },
    )


def group_result(rank, results):
    counts = {k: v["successes"] for k, v in results.items()}
    size = len(counts)
    if set(rank) != set(PLAYERS) or not size:
        raise ValueError("Missing strategy or outcome")
    prior = rank["prior"]["order"]
    budgets = sorted({b for b in BUDGETS if b < size} | {size})
    compare = {k: curve(rank[k]["order"], prior, counts, budgets) for k in PLAYERS}
    null = {str(b): uniform(list(counts.values()), b) for b in budgets}
    hist = Counter(counts.values())
    margins = {}
    for k, r in results.items():
        margin = r["margin_mdeg"]
        if (
            type(r["valid"]) is not int
            or not 0 <= r["valid"] <= 8
            or (r["valid"] == 8) != (margin is not None)
            or r["successes"] > r["valid"]
        ):
            raise ValueError("Inconsistent load validity")
        if margin is not None:
            if not math.isfinite(margin):
                raise ValueError("Nonfinite margin")
            margins[k] = margin
    best_margin = max(margins.values(), default=None)
    return dict(
        size=size,
        histogram=[hist[i] for i in range(9)],
        maximum=max(counts.values()),
        best=sorted(k for k, v in counts.items() if v == max(counts.values())),
        solved=sorted(k for k, v in counts.items() if v == 8),
        resolved=len(margins),
        max_margin_mdeg=best_margin,
        closest=sorted(k for k, v in margins.items() if v == best_margin),
        uniform=null,
        players=compare,
    )


def signed_errors(results):
    detail = {}
    for pair, sign in rule.service.AXES:
        label = rule.service.key(pair, sign)
        items = [r["directions"][label] for r in results.values()]
        diffs = [s["along_mdeg"] - s["estimate_mdeg"] for s in items if s["valid"]]
        if any(not math.isfinite(v) for v in diffs):
            raise ValueError("Invalid measured twist")
        detail[label] = dict(
            valid=len(diffs),
            passed=sum(s["passed"] for s in items),
            mean_mdeg=math.fsum(diffs) / len(diffs) if diffs else None,
            mae_mdeg=math.fsum(map(abs, diffs)) / len(diffs) if diffs else None,
        )
    return detail


def grade(plan, results):
    jobs = plan["jobs"]
    if set(jobs) != set(results) or len(jobs) != sum(COUNTS.values()):
        raise ValueError("Incomplete measurements")
    groups = {}
    passes = {}
    for g, n in COUNTS.items():
        mass = rule.GROUPS[g][-1]
        allowed = {k: results[k] for k, v in jobs.items() if v["group"] == g}
        if len(allowed) != n:
            raise ValueError("Changed mass groups")
        reduced = {k: score.base.reduced(r, mass) for k, r in allowed.items()}
        group = group_result(plan["ranks"][g], reduced)
        groups[g] = dict(**group, errors=signed_errors(allowed), mass_mDa=mass)
        passes.update({k: mass for k in group["solved"]})
    primary = groups["four"]
    compare = primary["players"]
    chosen = compare["league"]["budget"]["4"]["best"]
    prior = compare["prior"]["budget"]["4"]["best"]
    light = min(passes.values(), default=None)
    return dict(
        groups=groups,
        primary=len(primary["solved"]),
        league_minus_prior=chosen - prior,
        minimum_mDa=light,
        lightest=sorted(k for k, v in passes.items() if v == light),
        solved=sorted(passes),
        wheels=len(jobs),
        signed_loads=8 * len(jobs),
    )
