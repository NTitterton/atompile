"""Combine two readings of the same chain inventory before choosing one trade."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import exchange_results as prior

game, t = prior.api, prior.t
KINDS = ("agree", "original", "reverse", "third")
METHODS = ("base", *prior.METHODS)
VIEWS = (*t.VIEWS, "combined")


def combine(a, b):
    """Return a physical choice after reindexing. No preferred starting end."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not a.size or a.ndim != 1 or not np.isfinite([a, b]).all():
        raise ValueError("Need two aligned score vectors")
    with np.errstate(over="raise"):
        avg = (a + b) * 0.5
    return int(avg.argmax()), int(np.count_nonzero(avg == avg.max()))


def pair(row, original, reverse):
    n = len(row["chains"])
    edges = row["pairs"]
    totals = [
        prior.a.joint(values[:n], edges, flip)
        for values, flip in ((original, False), (reverse, True))
    ]
    hit, ties = combine(*totals)
    if combine(*reversed(totals)) != (hit, ties):
        raise ValueError("Reversal changed the selected pair")
    x, y = (int(v.argmax()) for v in totals)
    if x == y:
        if hit != x:
            raise ValueError("Lost a common maximizer")
        kind = "agree"
    else:
        kind = "original" if hit == x else "reverse" if hit == y else "third"
    return dict(
        original=x,
        reverse=y,
        combined=hit,
        kind=kind,
        tied=ties > 1,
        one_endpoint=sum(i != j for i, j in zip(edges[x], edges[y], strict=True)) == 1,
    )


def proposals(rows, answers, raw):
    if not rows or len({r["id"] for r in rows}) != len(rows) or set(raw) != set(t.VIEWS):
        raise ValueError("Need complete inventory and scores")
    for view in t.VIEWS:
        prior.choices.expand(raw[view], rows)
    results = {}
    for player in t.DESIGNERS:
        entries = []
        for i, row in enumerate(rows):
            decision = pair(row, *(raw[v][player][i] for v in t.VIEWS))
            if any(decision[v] != answers[v]["designers"][player][i] for v in t.VIEWS):
                raise ValueError("Changed submitted decision")
            entries.append(decision)
        counts = Counter(w["kind"] for w in entries)
        results[player] = dict(
            moves=[w["combined"] for w in entries],
            cases=[w["kind"] for w in entries],
            tied=sum(w["tied"] for w in entries),
            one_endpoint=sum(w["one_endpoint"] for w in entries),
            counts={k: counts[k] for k in KINDS},
        )
    return dict(ids=[row["id"] for row in rows], decisions=results)


def compare(matrices, combined, original, reverse):
    """Average the two separate payoffs, including all numerical failures."""
    triples = []
    for i, (data, new, x, y) in enumerate(zip(matrices, combined, original, reverse, strict=True)):
        if any(type(k) is not int or not 0 <= k < len(data) for k in (new, x, y)):
            raise ValueError("Illegal trade at row " + str(i))
        triples.append((data[new], data[x], data[y]))
    points = np.asarray(triples)
    rebased = points[:, 0] - (points[:, 1] + points[:, 2]) * 0.5
    return points, rebased


def describe(values):
    if not len(values):
        return dict(n=0)
    means = prior.averaged(values)
    return dict(
        n=len(values),
        **means,
        better=int((values[:, 0] > 0).sum()),
        worse=int((values[:, 0] < 0).sum()),
        same=int((values[:, 0] == 0).sum()),
    )


def grade(cases, gains, note, decisions):
    parents, rows = zip(*cases, strict=True)
    if decisions["ids"] != [r["id"] for r in rows]:
        raise ValueError("Different assignment")
    pool = [t.validate(vals, len(row["pairs"])) for vals, row in zip(gains, rows, strict=True)]
    submissions = decisions["decisions"]
    result = {}
    groups = {
        label: [i for i, p in enumerate(parents) if p["branch"] == label] for label in prior.ARMS
    }
    for i, p in enumerate(parents):
        groups.setdefault(p["branch"] + "." + str(p["seed"]), []).append(i)
    for offset, grid in enumerate(prior.GRIDS):
        matrices = [prior.measurements(q[:, 8 * offset : 8 * (offset + 1)]) for q in pool]
        by_player = {}
        for player in t.DESIGNERS:
            picks = submissions[player]
            by_player[player] = compare(
                matrices, picks["moves"], *(note[v]["designers"][player] for v in t.VIEWS)
            )
        stats = {}
        for method in METHODS:
            names = ["base"] if method == "base" else [f"{method}-{seed}" for seed in t.SEEDS]
            outcomes = np.stack([by_player[name][0] for name in names])
            paired = np.stack([by_player[name][1] for name in names])
            per_drawing = paired.mean(axis=0)
            kinds = np.asarray([submissions[name]["cases"] for name in names])
            if set(kinds.ravel()) - set(KINDS):
                raise ValueError("Incorrect trade match")
            stats[method] = dict(
                original=prior.averaged(outcomes[:, :, 1].mean(axis=0)),
                reverse=prior.averaged(outcomes[:, :, 2].mean(axis=0)),
                combined=prior.averaged(outcomes[:, :, 0].mean(axis=0)),
                single=prior.averaged(outcomes[:, :, 1:].mean(axis=(0, 2))),
                delta=describe(per_drawing),
                groups={name: describe(per_drawing[idx]) for name, idx in groups.items()},
                seeds={name: describe(by_player[name][1]) for name in names},
                cases={label: describe(paired[kinds == label]) for label in KINDS},
            )
        result[grid] = stats
    return dict(questions=len(rows), primary=result["original"]["league"]["delta"], grids=result)
