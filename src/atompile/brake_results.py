"""Score cut choices on a common motion grid. Resample whole questions within site pairs."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import brake_choices as play
from .fetch import digest

d, p, t = play.d, play.p, play.tasks
UNIT = d.SCALE * d.s.N
PANELS = ("test", "repeat")
ENSEMBLES = p.STAGES


def at(v, percent):
    """Exact linear percentile of sorted integer totals, as a fraction."""
    if (
        v.ndim != 1
        or not len(v)
        or v.dtype != np.int64
        or type(percent) is not int
        or percent not in (25, 975)
        or np.any(v[:-1] > v[1:])
    ):
        raise ValueError("Expected ordered differences and the registered tail")
    q, r = divmod((len(v) - 1) * percent, 1000)
    return (1000 - r) * int(v[q]) + r * int(v[min(q + 1, len(v) - 1)])


def resample(drafts, difference):
    if (
        len(drafts) != p.TEST
        or difference.shape != (p.TEST,)
        or difference.dtype != np.int64
        or np.max(np.abs(difference)) > UNIT
        or len(set(drafts)) != p.TEST
    ):
        raise ValueError("Use one bounded difference per held-out drawing")
    strata = {pair: [] for pair in d.PAIRS}
    for draft, value in zip(drafts, difference.tolist(), strict=True):
        strata[d.holes(draft)].append(value)
    if any(len(v) != 4 for v in strata.values()):
        raise ValueError("Require all 120 groups of four")
    groups = np.array(list(strata.values()), np.int64)
    gen = np.random.Generator(np.random.PCG64(p.SEED_RESAMPLE))
    batch = 250
    ids = np.arange(120)[None, :, None]
    sums = np.empty(p.DRAWS, np.int64)
    for left in range(0, p.DRAWS, batch):
        target = sums[left : left + batch]
        draw = gen.integers(0, 4, size=(len(target), 120, 4), dtype=np.int64)
        target[:] = groups[ids, draw].sum((1, 2))
    stamp = hashlib.sha256(sums.astype("<i8").tobytes()).hexdigest()
    sums.sort()
    intervals = [at(sums, q) for q in (25, 975)]
    return dict(
        groups=len(groups),
        per_group=4,
        draws=p.DRAWS,
        seed=p.SEED_RESAMPLE,
        sha256=stamp,
        below=int((sums < 0).sum()),
        zero=int((sums == 0).sum()),
        above=int((sums > 0).sum()),
        scaled=intervals,
        denominator=1000 * p.TEST * UNIT,
        range=[v / (1000 * p.TEST * UNIT) for v in intervals],
    )


def comparison(ours, other, selected, covered):
    x, y = selected[ours], selected[other]
    delta = x - y
    change = covered[ours] - covered[other]
    return dict(
        left=ours,
        right=other,
        win=int((delta > 0).sum()),
        tie=int((delta == 0).sum()),
        loss=int((delta < 0).sum()),
        credit=int(delta.sum()),
        mean=int(delta.sum()) / (UNIT * len(x)),
        robust_change=int(change.sum()),
        more_starts=int((change > 0).sum()),
        fewer_starts=int((change < 0).sum()),
        equal_starts=int((change == 0).sum()),
    )


def assignments(votes, n):
    out = {}
    for name, results in votes.items():
        if (
            not name
            or name in ("oracle", "uniform")
            or len(results) != n
            or any(w not in d.ACTIONS for w in results)
        ):
            raise ValueError("Incomplete list or unknown action")
        out[name] = np.array([d.ACTIONS.index(v) for v in results], np.int64)
    if not {*ENSEMBLES, "base", "zero", "local", "position", "constant"}.issubset(out):
        raise ValueError("Need the registered actors and controls")
    return out


def inspectors(challenges, table, indices):
    n = len(table)
    out = {}
    if not set(ENSEMBLES).issubset(challenges):
        raise ValueError("Need all inspection ensembles")
    for labels in challenges.values():
        if len(labels) != n or any(type(j) is not int or not 0 <= j < 16 for j in labels):
            raise ValueError("Wrong opening")
    best = table.max(1)
    axis = np.arange(n)
    for method in ENSEMBLES:
        trials = table[axis, indices[method]]
        regret = best - trials
        top = regret.max(1)
        agents = {}
        for name, v in challenges.items():
            taken = regret[axis, v]
            agents[name] = dict(
                regret=int(taken.sum()) / (n * p.DIVISOR),
                total=int(taken.sum()),
                score=int(trials[axis, v].sum()) / (n * p.DIVISOR),
                optimal=int((taken == top).sum()),
                positive=int((taken > 0).sum()),
                openings=np.bincount(v, minlength=16).tolist(),
            )
        out[method] = dict(
            worst=int(top.sum()) / (n * p.DIVISOR),
            uniform=int(regret.sum()) / (16 * n * p.DIVISOR),
            policies=agents,
        )
    return out


def report(drafts, table, counts, votes, challenges):
    n = len(drafts)
    if (
        not n
        or table.shape != (n, 16, 16)
        or table.dtype != np.int64
        or counts.dtype != np.int64
        or counts.shape != (n, 16)
        or len(set(drafts)) != n
        or table.min() < 0
        or table.max() > p.DIVISOR
        or counts.min() < 0
        or counts.max() > 128
        or np.any(table.sum(2) > counts * d.SCALE)
    ):
        raise ValueError("Wrong game or coverage totals")
    credits = table.sum(2)
    ids = assignments(votes, n)
    ids["oracle"] = credits.argmax(1)
    winner = credits.max(1)
    row = np.arange(n)
    selected = {k: credits[row, j] for k, j in ids.items()}
    coverage = {k: counts[row, j] for k, j in ids.items()}
    statistics = {}
    for name, values in selected.items():
        rank = 1 + (credits > values[:, None]).sum(1)
        ties = (credits == values[:, None]).sum(1)
        statistics[name] = dict(
            credit=int(values.sum()),
            mean=int(values.sum()) / (n * UNIT),
            robust=int(coverage[name].sum()),
            starts=float(coverage[name].mean()),
            shortfall=int((winner - values).sum()) / (n * UNIT),
            rank=float(rank.mean()),
            ranks=np.bincount(rank, minlength=17)[1:].tolist(),
            best=int((values == winner).sum()),
            sole_best=int(((values == winner) & (ties == 1)).sum()),
            tied_best=int(((values == winner) & (ties > 1)).sum()),
            answers=np.bincount(ids[name], minlength=16).tolist(),
        )
    deltas = {}
    for name in ids:
        if name == "league":
            continue
        delta = comparison("league", name, selected, coverage)
        delta["identical"] = int((ids["league"] == ids[name]).sum())
        deltas[name] = delta
    uniform = dict(
        mean=int(credits.sum()) / (16 * n * UNIT),
        starts=float(counts.mean()),
        rank=float((1 + (credits[:, :, None] > credits[:, None, :]).sum(1)).mean()),
        best=float((credits == winner[:, None]).sum() / 16),
        shortfall=int((winner[:, None] - credits).sum()) / (16 * n * UNIT),
    )
    return dict(
        questions=n,
        actions=n * 16,
        actors=statistics,
        uniform=uniform,
        deltas=deltas,
        inspectors=inspectors(challenges, table, ids),
        oracle=[d.ACTIONS[i] for i in ids["oracle"]],
        gain=(selected["league"] - selected["supervised"]).tolist(),
        coverage=(coverage["league"] - coverage["supervised"]).tolist(),
    )


def panel(split, drafts, rows, doc):
    if split not in PANELS or d.names(drafts, split) != list(rows):
        raise ValueError("Unexpected panel or order")
    table = t.matrix(drafts, rows)
    counts = np.array(
        [[rows[w].robust.bit_count() for w in d.choices(q)] for q in drafts], np.int64
    )
    data = report(drafts, table, counts, doc["votes"][split], doc["challenges"][split])
    if split == "test":
        data["sensitivity"] = resample(drafts, np.array(data["gain"], np.int64))
    else:
        num = Counter(w for q in drafts for w in d.choices(q))
        if Counter(num.values()) != {1: 1080, 15: 48, 120: 1}:
            raise ValueError("Different repeating family")
        w = doc["selected"]["word"]
        current = rows[w]
        data["nomination"] = dict(
            word=w,
            coarse=current.summary(),
            baseline=rows[d.REFERENCE].summary(),
            shared=t.score.paired(rows[d.REFERENCE], current),
        )
    return data


def grade(plan, votes, test, rims):
    doc, drafts = play.verify(plan, votes)
    grades = {}
    for split, pin in zip(PANELS, (test, rims), strict=True):
        group = drafts[split]
        rows = t.load_rows(split, doc["design"], pin, group, votes)
        grades[split] = panel(split, group, rows, doc)
    return dict(
        version="brake-results-1",
        rules=p.PIN,
        protocol=d.PIN,
        design=doc["design"],
        training=doc["training"],
        fit=doc["job"]["fit"],
        challenges=plan,
        votes=votes,
        test=test,
        rims=rims,
        scoring=digest(Path(__file__)),
        reader=play.source(),
        panels=grades,
        primary=grades["test"]["deltas"]["supervised"],
        sensitivity=grades["test"]["sensitivity"],
    )
