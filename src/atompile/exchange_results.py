"""Grade legal chain pairs by their weakest gain, with matched order and grid checks."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import exchange_choices as choices

t, a, api = choices.t, choices.a, choices.api
METRICS = ("score", "pass_all", "fraction_pass", "any_weaker", "strict_gain", "failed", "best")
PLAYERS = (*t.DESIGNERS, *t.CONTROLS, "parent", "uniform", "hindsight")
METHODS = t.ARMS[:3]
ARMS = ("fixed", "updated")
GRIDS = ("original", "shifted")


def before(parents, all_parents):
    """Check selection and keep every omitted parent in the all-parent contrast."""
    old = {p["id"]: (p["branch"], p["seed"]) for p in all_parents}
    ids = [p["id"] for p in parents]
    if (
        not ids
        or len(old) != len(all_parents)
        or len(set(ids)) != len(ids)
        or any(old[p["id"]] != (p["branch"], p["seed"]) for p in parents)
        or set(p["branch"] for p in parents) != set(ARMS)
    ):
        raise ValueError("Missing original drawings or search history")
    active = set(ids)
    return [k for k in old if k not in active]


def measurements(gains):
    """One row for each legal choice. Percentages include all failed calculations."""
    low = gains.min(axis=1)
    score = t.bounded(low)
    checks = gains >= 2000
    return np.column_stack(
        (
            score,
            checks.all(axis=1),
            checks.mean(axis=1),
            (low < 0) & (low != t.FAILED),
            low > 0,
            low == t.FAILED,
            low == low.max(),
        )
    )


def pick(gains, actions):
    menu = measurements(gains)
    first = int(gains.min(axis=1).argmax())
    result = {key: menu[i] for key, i in actions.items()}
    result["hindsight"] = menu[first]
    result["parent"] = np.zeros(len(METRICS), dtype=np.float64)
    result["uniform"] = menu.mean(axis=0)
    return result


def averaged(matrix):
    return {key: float(value) for key, value in zip(METRICS, matrix.mean(axis=0), strict=True)}


def describe(values):
    out = {key: averaged(v) for key, v in values.items()}
    for phase in METHODS:
        out[phase] = averaged(by_seed(values, phase).mean(axis=0))
    return out


def by_seed(values, key):
    if key in METHODS:
        return np.stack([values[f"{key}-{s}"] for s in t.SEEDS])
    return np.stack([values[key]] * len(t.SEEDS))


def contrast(values, left, right, parents, original):
    diff = by_seed(values, left) - by_seed(values, right)
    delta = diff.mean(axis=0)

    def result(idx):
        if not len(idx):
            return dict(n=0)
        p = delta[idx, 0]
        return dict(
            n=len(idx),
            mean=float(p.mean()),
            pass_change=float(delta[idx, 1].mean()),
            higher=int((p > 0).sum()),
            tied=int((p == 0).sum()),
            lower=int((p < 0).sum()),
            seeds={str(s): float(diff[j, idx, 0].mean()) for j, s in enumerate(t.SEEDS)},
        )

    arms = {}
    groups = {}
    for branch in ARMS:
        rows = [i for i, p in enumerate(parents) if p["branch"] == branch]
        arms[branch] = result(rows)
        for seed in sorted({q["seed"] for q in original if q["branch"] == branch}):
            groups[f"{branch}.{seed}"] = result([i for i in rows if parents[i]["seed"] == seed])
    return dict(
        **result(list(range(len(parents)))),
        all_parents=float(delta[:, 0].sum() / len(original)),
        arm_balanced=math.fsum(v["mean"] for v in arms.values()) / len(arms),
        arms=arms,
        groups=groups,
    )


def opposition(gains, actions, tests, probabilities):
    """Tester outcome at the submitted chain pair, plus uniform and exact best replies."""
    matrix = t.bounded(gains)
    pay = (matrix + matrix.min(axis=1, keepdims=True)) / 2
    result = {}
    for player, index in tests.items():
        d = probabilities[player]
        if not (
            d.shape == (8,)
            and np.all(d >= 0)
            and abs(d.sum() - 1) < 1e-10
            and int(d.argmax()) == index
        ):
            raise ValueError("Different tester choice")
        out = {}
        for key, choice in actions.items():
            v = pay[choice]
            out[key] = np.asarray([v[index], v @ d, v.mean(), v.min(), float(v[index] == v.min())])
        result[player] = out
    return result


def panel(parents, all_parents, gains, picks, controls, attacks):
    result = {k: [] for k in PLAYERS}
    replies = {k: {} for k in t.TESTERS}
    order = {**picks["designers"], **controls}
    for i, v in enumerate(gains):
        actions = {name: seq[i] for name, seq in order.items()}
        chosen = pick(v, actions)
        for name in PLAYERS:
            result[name].append(chosen[name])
        against = opposition(
            v,
            actions,
            {k: q[i] for k, q in picks["testers"].items()},
            {k: prob[i] for k, prob in attacks.items()},
        )
        for k, table in against.items():
            for name, entry in table.items():
                replies[k].setdefault(name, []).append(entry)
    values = {k: np.stack(sub) for k, sub in result.items()}
    metrics = ("selected", "mixed", "uniform", "worst", "picked_weakest")
    for tester in t.TESTERS:
        replies[tester] = {
            k: dict(zip(metrics, np.mean(v, axis=0).tolist(), strict=True))
            for k, v in replies[tester].items()
        }
    comparisons = {}
    for key in ("supervised", "direct", "base", *t.CONTROLS, "uniform"):
        comparisons["league-" + key] = contrast(values, "league", key, parents, all_parents)
    return dict(controllers=describe(values), paired=comparisons, testers=replies)


def agreement(answers, rows):
    result = {}
    for name in t.DESIGNERS:
        counts = Counter()
        for j, row in enumerate(rows):
            first, second = [answers[v]["designers"][name][j] for v in t.VIEWS]
            i, k = row["pairs"][first]
            u, v = row["pairs"][second]
            counts.update(
                same_pair=int(first == second), same_removal=int(i == u), same_fill=int(k == v)
            )
        result[name] = dict(counts)
    return result


def report(cases, gains, all_parents, answers, attacks):
    parents, rows = zip(*cases, strict=True)
    missing = before(parents, all_parents)
    t.deployed(answers, rows)
    if set(attacks) != set(t.VIEWS):
        raise ValueError("Missing alternate order")
    grids = {}
    for j, label in enumerate(GRIDS):
        actual = [
            t.validate(v, len(row["pairs"]))[:, 8 * j : 8 * j + 8]
            for v, row in zip(gains, rows, strict=True)
        ]
        grids[label] = {
            view: panel(
                parents, all_parents, actual, answers[view], answers["controls"], attacks[view]
            )
            for view in t.VIEWS
        }
    groups = Counter(q["branch"] + "." + str(q["seed"]) for q in parents)
    return dict(
        available=len(rows),
        total=len(all_parents),
        skipped=missing,
        groups=dict(sorted(groups.items())),
        trades=sum(len(row["pairs"]) for row in rows),
        unresolved=sum(int((v[:, 0] == t.FAILED).sum()) for v in gains),
        primary=grids["original"]["original"]["paired"]["league-supervised"],
        same=agreement(answers, rows),
        results=grids,
    )
