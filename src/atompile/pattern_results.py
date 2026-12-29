"""Read stationary Whole Pattern scores, paired comparisons and hindsight controls."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import pattern_choices as p

a, game, teacher = p.a, p.game, p.teacher
c = teacher.c
ROSTER = (*p.ALL, *teacher.AFTER)
BRANCHES = a.ARMS[:3]
SCALE = c.DENOM


def one_site(panel, site, draws, blocked, reverse=False):
    if panel.part != "test" or set(draws) != set(p.ALL):
        raise ValueError("Use all precommitted test submissions")
    game.integer(site, game.SIZE["test"])
    sums = panel.sums()
    tables = c.windows(sums)
    cached = {}
    output = []
    for k in range(game.BANDS["test"]):
        index = site * game.BANDS["test"] + k
        targets = teacher.hindsight(c.summed(sums, k), blocked, reverse)
        window = c.band(tables, k)
        supplied = {name: row[index] for name, row in draws.items()}
        supplied.update({name: v["word"] for name, v in targets.items()})
        responses = {}
        for word in sorted(set(supplied.values())):
            illegal = game.read(word) in blocked
            if word not in cached:
                cached[word] = panel.at(word)
            ratings = c.per_load(c.band(cached[word].T, k).T, illegal)
            view = window[:, np.arange(16), c.selected(word)].sum(1)
            if illegal:
                view += c.ANGLES * c.ILLEGAL**2
            if view.tolist() != ratings["cost"]:
                raise ValueError("Different angular and local cost")
            if not illegal and sum(ratings["cost"]) < targets["hindsight"]["cost"]:
                raise ValueError("Better than computed mean optimum")
            responses[word] = ratings
        for target in targets.values():
            paid = responses[target["word"]]
            if paid["illegal"] or sum(paid["cost"]) != target["cost"]:
                raise ValueError("Invalid hindsight solution")
        output.append(dict(id=index, selected=supplied, results=responses, hindsight=targets))
    return output


def observed(row, key):
    return row["results"][row["selected"][key]]


def worst(x):
    return max(x["cost"])


def complete(x):
    return not (x["illegal"] or sum(x["missed"]))


def summary(rows, keys):
    cases = [observed(row, key) for row in rows for key in keys]
    n = len(cases)
    if not n:
        raise ValueError("No policy results")
    names = [row["selected"][key] for row in rows for key in keys]
    usable = [x for x in cases if complete(x)]
    places = n * 8 * c.ANGLES
    missing = sum(sum(x["missed"]) for x in cases)
    return dict(
        submissions=n,
        unique=len(set(names)),
        periods={
            str(k): sum(word == word[:k] * (16 // k) for word in names) for k in (1, 2, 4, 8, 16)
        },
        balanced=sum(not x["illegal"] for x in cases),
        all_eight=len(usable),
        unclipped_all_eight=sum(not sum(x["clipped"]) for x in usable),
        valid_loads=sum(x["missed"].count(0) for x in cases if not x["illegal"]),
        measured_poses=places,
        acceptable_poses=places - missing,
        clipped=sum(sum(x["clipped"]) for x in cases),
        mean=sum(sum(x["cost"]) for x in cases) / (n * 8 * SCALE),
        worst=sum(map(worst, cases)) / (n * SCALE),
        rms=math.sqrt(sum(sum(x["unclipped"]) for x in usable) / (len(usable) * 8 * SCALE))
        if usable
        else None,
        worst_loads=dict(sorted(Counter(str(x["cost"].index(worst(x))) for x in cases).items())),
    )


def paired(rows, left, right):
    """Pair first on seed and request. Compare sums before dividing, keeping Python ints."""
    pairs = list(zip(left, right, strict=True))
    if not pairs or not rows:
        raise ValueError("Need matched proposals")
    game_delta = []
    variation = []
    changed = 0
    full = []
    for row in rows:
        ds = []
        means = []
        for i, j in pairs:
            x, y = observed(row, i), observed(row, j)
            changed += int(row["selected"][i] != row["selected"][j])
            ds.append(worst(x) - worst(y))
            means.append(sum(x["cost"]) - sum(y["cost"]))
            if complete(x) and complete(y):
                full.append((sum(x["unclipped"]), sum(y["unclipped"])))
        game_delta.append(sum(ds))
        variation.append(sum(means))
    n = len(pairs) * len(rows)
    return dict(
        requests=len(rows),
        pairs=n,
        changed=changed,
        lower=sum(v < 0 for v in game_delta),
        higher=sum(v > 0 for v in game_delta),
        tied=game_delta.count(0),
        worst_ticks=sum(game_delta),
        worst=sum(game_delta) / (n * SCALE),
        mean=sum(variation) / (8 * n * SCALE),
        common=len(full),
        rms=(
            [math.sqrt(sum(items) / (len(full) * 8 * SCALE)) for items in zip(*full, strict=True)]
            if full
            else None
        ),
    )


def attacks(rows, key, choices, probabilities):
    if len(choices) != len(rows) or probabilities.shape != (len(rows), 8):
        raise ValueError("Wrong number of attacks")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid tester distributions")
    picked = []
    mean = []
    expected = []
    maximum = []
    informative = hits = 0
    for row, selected, q in zip(rows, choices, probabilities, strict=True):
        game.integer(selected, 8)
        if q[selected] != q.max():
            raise ValueError("Tester did not use a maximizing action")
        vals = observed(row, key)["cost"]
        picked.append(vals[selected])
        mean.append(sum(vals))
        expected.append(math.fsum(cost * p for cost, p in zip(vals, q, strict=True)))
        maximum.append(max(vals))
        if max(vals) != min(vals):
            informative += 1
            hits += int(vals[selected] == max(vals))
    n = len(rows)
    return dict(
        target=key,
        plays=n,
        informative=informative,
        worst_hits=hits,
        chosen=sum(picked) / (n * SCALE),
        uniform=sum(mean) / (n * SCALE * 8),
        stochastic=math.fsum(expected) / (n * SCALE),
        worst=sum(maximum) / (n * SCALE),
        actions=np.bincount(choices, minlength=8).tolist(),
    )


def contrasts(rows):
    group = {k: [a.label(s, k) for s in game.SEEDS] for k in BRANCHES}
    pairs = {}
    for i, j in (("league", "supervised"), ("league", "direct"), ("direct", "supervised")):
        pairs[i + "-" + j] = paired(rows, group[i], group[j])
    for ref in ("base", *teacher.RULES, *teacher.AFTER):
        pairs["league-" + ref] = paired(rows, group["league"], [ref] * len(game.SEEDS))
    return pairs


def grade(rows, designs, loads, probs):
    if (
        len(rows) != p.N
        or [r["id"] for r in rows] != list(range(p.N))
        or set(designs) != set(p.ALL)
        or set(loads) != set(a.TESTERS)
        or set(probs) != set(a.TESTERS)
        or any(
            set(r["selected"]) != set(ROSTER)
            or any(r["selected"][k] != designs[k][r["id"]] for k in p.ALL)
            for r in rows
        )
    ):
        raise ValueError("Changed requests, players or decisions")
    report = {}
    testers = {}
    seeds = {}
    for s in game.SEEDS:
        test = a.label(s, "tester")
        testers[test] = {
            role: attacks(rows, a.label(s, role), loads[test], probs[test]) for role in BRANCHES
        }
        seeds[str(s)] = paired(rows, [a.label(s, "league")], [a.label(s, "supervised")])
    for k in ROSTER:
        report[k] = summary(rows, [k])
    for k in BRANCHES:
        report[k] = summary(rows, [a.label(s, k) for s in game.SEEDS])
    groups = {}
    qty = game.BANDS["test"]
    for label, width in (("register", 8), ("offset", 4)):
        pieces = {}
        for v in range(width):
            subset = [
                r
                for r in rows
                if (r["id"] // qty % 8 if label == "register" else r["id"] // qty // 8) == v
            ]
            if len(subset) != p.N // width:
                raise ValueError("Wrong number in a placement group")
            roles = {k: summary(subset, [a.label(s, k) for s in game.SEEDS]) for k in BRANCHES}
            pieces[str(v)] = dict(branches=roles, differences=contrasts(subset))
        groups[label] = pieces
    diffs = contrasts(rows)
    for parts in groups.values():
        for name, result in diffs.items():
            if (
                sum(r["differences"][name]["worst_ticks"] for r in parts.values())
                != result["worst_ticks"]
            ):
                raise ValueError("Different total after stratifying")
    primary = diffs["league-supervised"]
    if sum(z["worst_ticks"] for z in seeds.values()) != primary["worst_ticks"]:
        raise ValueError("Different paired totals by seed")
    return dict(
        primary=primary, players=report, pairs=diffs, seeds=seeds, groups=groups, testers=testers
    )
