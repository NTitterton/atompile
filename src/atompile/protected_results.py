"""Score protected proposals, with a paired bootstrap over complete initial drawings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import protected_starts as p
from .fetch import digest

g = p.g
TAPE = p.REPORT.with_name(p.REPORT.name + ".gz")
LIMIT = 10_000_000
LABELS = ("wins", "recovered", "broken", "protected", "net")
POLICIES = (*p.METHODS, "best")


def column(rows, name):
    if name not in LABELS or not 1 <= len(rows) <= p.N:
        raise ValueError("Unexpected field or number of tasks")
    return np.array([x[name] for x in rows], dtype=np.int64)


def summary(items):
    wins, recovered, broken, protected, net = (column(items, k) for k in LABELS)
    if (
        not np.array_equal(wins, (recovered > 0) & (broken == 0))
        or not np.array_equal(net, recovered - broken)
        or not np.array_equal(protected, wins * recovered)
        or (recovered < 0).any()
        or (broken < 0).any()
        or (broken + recovered > p.s.N).any()
    ):
        raise ValueError("Inconsistent repair outcomes")
    return dict(
        gears=len(items),
        wins=int(wins.sum()),
        rate=float(wins.mean()),
        protected=int(protected.sum()),
        improved=int((net > 0).sum()),
        flat=int((net == 0).sum()),
        worse=int((net < 0).sum()),
        lost_any=int((broken > 0).sum()),
        improved_but_broke=int(((net > 0) & (broken > 0)).sum()),
        positive=int(net.clip(min=0).sum()),
        signed=int(net.sum()),
        total_recovered=int(recovered.sum()),
        total_broken=int(broken.sum()),
        changes=int((recovered + broken).sum()),
    )


def full_stats(before, after):
    if type(after) is not list or len(after) != g.ACTIONS:
        raise ValueError("Need every one-tooth replacement on each drawing")
    all_rows = [p.compare(before, b) for b in after]
    # Hindsight picks maximize protected gain, then prefer the first legal move.
    best = max(range(g.ACTIONS), key=lambda j: all_rows[j]["protected"])
    return all_rows, best


def delta_name(left, right):
    return left + "-minus-" + right


def resample(matrix):
    if (
        matrix.ndim != 2
        or matrix.dtype != np.int64
        or not 1 <= len(matrix) <= p.N
        or not 1 <= matrix.shape[1] <= 24
        or np.abs(matrix.astype(float)).max() > 1
    ):
        raise ValueError("Need paired event differences")
    cfg = p.SAMPLING
    gen = np.random.default_rng(cfg["seed"])
    n = len(matrix)
    distribution = np.empty((cfg["draws"], matrix.shape[1]))
    for i in range(0, cfg["draws"], cfg["block"]):
        batch = distribution[i : i + cfg["block"]]
        sample = gen.integers(0, n, size=(len(batch), n))
        # Count multiplicities once. All policies use the very same resampled drafts.
        ids = sample + n * np.arange(len(batch))[:, None]
        counts = np.bincount(ids.ravel(), minlength=len(batch) * n).reshape(len(batch), n)
        batch[:] = (counts @ matrix) / n
    return np.percentile(distribution, cfg["interval"], axis=0, method=cfg["method"]).T


def contrasts(records, pairs, *, bootstrap=True):
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("Need unique paired comparisons")
    allkeys = {k for pair in pairs for k in pair}
    if any(len(records[k]) != len(records[pairs[0][0]]) for k in allkeys):
        raise ValueError("Misaligned groups")
    gaps = []
    for a, b in pairs:
        for k in (a, b):
            if any(type(v["wins"]) is not int or v["wins"] not in (0, 1) for v in records[k]):
                raise ValueError("Expect binary wins")
        gaps.append(column(records[a], "wins") - column(records[b], "wins"))
    intervals = resample(np.column_stack(gaps)) if bootstrap else None
    out = {}
    for j, (a, b) in enumerate(pairs):
        diff = gaps[j]
        out[delta_name(a, b)] = dict(
            count=int(diff.sum()),
            rate=float(diff.mean()),
            left_only=int((diff > 0).sum()),
            right_only=int((diff < 0).sum()),
            both=int((column(records[a], "wins") * column(records[b], "wins")).sum()),
            neither=int(((column(records[a], "wins") + column(records[b], "wins")) == 0).sum()),
            interval=intervals[j].tolist() if bootstrap else None,
        )
    return out


def validate_actions(choices):
    if set(choices) != set(p.MODES):
        raise ValueError("Expected the four registered observation modes")
    for row in choices.values():
        if set(row) != set(p.METHODS) or any(
            type(jobs) is not list
            or len(jobs) != p.N
            or any(type(i) is not int or not 0 <= i < g.ACTIONS for i in jobs)
            for jobs in row.values()
        ):
            raise ValueError("Incomplete or out-of-range choices")


def grade(plan, observed, alternatives, ballot):
    """Grade the fixed selections even when a repair breaks an old start."""
    choices = ballot["actions"]
    validate_actions(choices)
    if len(observed) != p.N or len(alternatives) != p.N or len(plan["drafts"]) != p.N:
        raise ValueError("Keep every draft")
    records = {mode: {k: [] for k in p.METHODS} for mode in p.MODES}
    best = []
    selected = []
    labels = []
    max_gain = 0
    sum_gain = 0
    sum_hits = 0
    sum_broken = 0
    sum_net = 0
    heights = []
    for i, (source, attempts) in enumerate(zip(observed, alternatives, strict=True)):
        if len(source) != 1:
            raise ValueError("Need a single original")
        rows, j = full_stats(source[0].passed, [x.passed for x in attempts])
        best.append(rows[j])
        selected.append(j)
        labels.append([[r["recovered"], r["broken"]] for r in rows])
        count = sum(r["wins"] for r in rows)
        heights.append(count)
        max_gain += max(0, max(r["net"] for r in rows))
        sum_gain += sum(r["protected"] for r in rows)
        sum_hits += count
        sum_broken += sum(r["broken"] for r in rows)
        sum_net += sum(r["net"] for r in rows)
        for mode, methods in records.items():
            for k, track in methods.items():
                track.append(rows[choices[mode][k][i]])
    actual = records["observed"]
    comparison = contrasts(actual, p.COMPARISONS)
    shift = {}
    for k in ("prior", "base", "net", "supervised", "uniform", "league"):
        by_mode = {m: records[m][k] for m in p.MODES}
        pairs = [("observed", m) for m in p.MODES[1:]]
        shift[k] = contrasts(by_mode, pairs)
    totals = {
        mode: {k: summary(items) for k, items in tab.items()} for mode, tab in records.items()
    }
    detail = dict(
        words=plan["drafts"],
        columns=["recovered", "broken"],
        alternatives=labels,
        best_protected_action=selected,
    )
    upper = summary(best)
    result = dict(
        population=p.N,
        alternatives=p.N * g.ACTIONS,
        launches=p.N * g.G * p.s.N,
        previous=sum(item[0].passed.bit_count() for item in observed),
        methods=totals,
        best_protected_wins=upper["wins"],
        best_protected_starts=upper["protected"],
        maximum_positive=max_gain,
        strict_wins=sum_hits,
        wins_per_drawing=np.bincount(heights, minlength=g.G).tolist(),
        uniform_random=dict(
            wins=sum_hits / g.ACTIONS,
            rate=sum_hits / (p.N * g.ACTIONS),
            protected=sum_gain / g.ACTIONS,
            signed=sum_net / g.ACTIONS,
            broken=sum_broken / g.ACTIONS,
        ),
        primary=comparison[delta_name(*p.COMPARISONS[0])],
        comparisons=comparison,
        feedback=shift,
        resampling=dict(**p.SAMPLING, unit="draft"),
        payload=g.stamp(detail),
        scorer=digest(Path(__file__)),
    )
    return result, detail
