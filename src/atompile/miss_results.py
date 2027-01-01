"""Replay frozen orders on complete measurements. Compute cost in signed tests only."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import first_miss as m
from . import sign_results as signs
from .fetch import digest

p = m.p
BUDGETS = (1, 2, 4, 8)
REASONS = ("pass", "invalid", "return", "low", "high")


def labels(result):
    """Keep physically interpretable failures distinct from invalid attempts."""
    passed = p.outcome(result)
    reasons = []
    for key, ok in zip(p.LABELS, passed, strict=True):
        row = result["directions"][key]
        if row["load"] != (1070 if key[-1] == "+" else -1070):
            raise ValueError("Different signed test")
        if not row["valid"]:
            why = "invalid"
        elif not row["returns"]:
            why = "return"
        elif row["along_mdeg"] < 20:
            why = "low"
        elif row["along_mdeg"] > 40:
            why = "high"
        else:
            why = "pass"
        if ok != (why == "pass"):
            raise ValueError("Inconsistent stopping label")
        reasons.append(why)
    if (
        type(result["valid"]) is not int
        or result["valid"] != 8 - reasons.count("invalid")
        or result["returned"] != sum(d["returns"] for d in result["directions"].values())
    ):
        raise ValueError("Inconsistent totals")
    return reasons


def stop(schedule, reasons, skip_invalid=False):
    """A miss on test eight costs as much as an all-pass, but the decisions differ."""
    if len(reasons) != 8 or any(r not in REASONS for r in reasons):
        raise ValueError("Need complete signed labels")
    for spent, i in enumerate(m.order(schedule), 1):
        r = reasons[i]
        if r != "pass" and not (skip_invalid and r == "invalid"):
            return spent, i
    return 8, None


def detail(orders, truth, skip_invalid):
    if not truth or len(orders) != len(truth):
        raise ValueError("Unpaired test schedules")
    costs, first, decisions = [], [], []
    for schedule, y in zip(orders, truth, strict=True):
        spent, i = stop(schedule, y, skip_invalid)
        costs.append(spent)
        first.append(i)
        decisions.append(y[i] if i is not None else ("unknown" if "invalid" in y else "pass"))
    return dict(tests=costs, first=first, decision=decisions)


def totals(record, subset):
    costs = [record["tests"][i] for i in subset]
    decisions = Counter(record["decision"][i] for i in subset)
    found = [record["tests"][i] for i in subset if record["first"][i] is not None]
    return dict(
        tests=sum(costs),
        saved=len(costs) * 8 - sum(costs),
        by_budget={str(b): sum(v <= b for v in found) for b in BUDGETS},
        outcomes=dict(decisions),
    )


def paired(ref, test, subset):
    diff = [ref["tests"][i] - test["tests"][i] for i in subset]
    return dict(
        saved=sum(diff),
        fewer=sum(n > 0 for n in diff),
        more=sum(n < 0 for n in diff),
        tied=diff.count(0),
        histogram={str(k): v for k, v in sorted(Counter(diff).items())},
    )


def bounds(truth, skip_invalid):
    masks = [[int(r == "pass" or (skip_invalid and r == "invalid")) for r in row] for row in truth]
    fails = [8 - sum(row) for row in masks]
    # Expected minimum position of f>0 marks among 8 in random order is 9/(f+1).
    expected = sum(Fraction(9, 1 + n) if n else Fraction(8) for n in fails)
    return dict(
        full=len(fails) * 8,
        all_pass=sum(y.count("pass") == 8 for y in truth),
        no_stop=fails.count(0),
        stop_available=len(fails) - fails.count(0),
        uniform=dict(numerator=expected.numerator, denominator=expected.denominator),
        best_possible=sum(1 if n else 8 for n in fails),
        hindsight_fixed=m.fit(masks),
    )


def comparisons(traces, truth, subset, skip_invalid):
    state = bounds([truth[i] for i in subset], skip_invalid)
    ref = traces["margin"]
    entries = {}
    for method, d in traces.items():
        result = totals(d, subset)
        if not (
            state["best_possible"] <= result["tests"] <= state["full"]
            and result["by_budget"]["8"] == state["stop_available"]
            and result["outcomes"].get("pass", 0) == state["all_pass"]
        ):
            raise ValueError("Inconsistent signed test count")
        entries[method] = dict(**result, against_margin=paired(ref, d, subset))
    return dict(drawings=len(subset), limits=state, methods=entries)


def resample(groups, delta, cfg):
    """Descriptive sensitivity to the composition of this family of drawing variants."""
    rng = np.random.Generator(np.random.PCG64(cfg["seed"]))
    draws = cfg["draws"]
    totals = np.zeros(draws, dtype=np.int64)
    for k in p.FRESH:
        v = np.asarray([delta[i] for i in groups[k]], dtype=np.int64)
        if len(v) != p.FRESH[k]:
            raise ValueError("Different resampling strata")
        totals += rng.choice(v, size=(draws, len(v))).sum(axis=1)
    lo, hi = np.quantile(totals, [0.025, 0.975], method="inverted_cdf")
    return dict(total=sum(delta), p025=int(lo), p975=int(hi), draws=draws, seed=cfg["seed"])


def evaluate(orders, truth, groups, cfg=None):
    if set(orders) != set(m.METHODS) or not truth or not groups or "all" in groups:
        raise ValueError("Need all scoring methods and test strata")
    indices = list(range(len(truth)))
    if (
        set.union(*(set(v) for v in groups.values())) != set(indices)
        or any(
            not v or len(v) != len(set(v)) or any(type(i) is not int for i in v)
            for v in groups.values()
        )
        or (cfg is not None and (set(groups) != set(p.FRESH) or len(truth) != p.TEST))
    ):
        raise ValueError("Changed group membership")
    output = {}
    for k, skip in (("study", False), ("valid_only", True)):
        traces = {method: detail(o, truth, skip) for method, o in orders.items()}
        panels = {
            name: comparisons(traces, truth, ids, skip)
            for name, ids in ({"all": indices} | groups).items()
        }
        delta = [
            a - b for a, b in zip(traces["margin"]["tests"], traces["league"]["tests"], strict=True)
        ]
        effect = panels["all"]["methods"]["league"]["against_margin"]
        if sum(delta) != effect["saved"]:
            raise ValueError("Wrong primary comparison")
        output[k] = dict(
            effect=effect,
            difference=delta,
            traces=traces,
            panels=panels,
            resampled=None if cfg is None else resample(groups, delta, cfg),
        )
    return dict(truth=truth, groups=groups, **output)


def grade(orders, forces, scores):
    board, plans = m.locked(orders)
    cfg = m.settings()["primary"]
    pins = plans["inputs"]
    proof = m.checked(p.REPORT, scores)
    if p.encode(proof) != p.encode(signs.report(pins[str(p.PLAN)], pins[str(p.PRED)], forces)):
        raise ValueError("Different Eight Signs results")
    record = m.checked(signs.MEASURED, forces, 24_000_000)
    cases = board["evaluation"]
    truth = [labels(record["results"][r["name"]]) for r in cases]
    groups = {k: [i for i, r in enumerate(cases) if r["group"] == k] for k in p.FRESH}
    if [[int(r == "pass") for r in row] for row in truth] != proof["decision"]["observed"] or proof[
        "decision"
    ]["names"] != plans["names"]:
        raise ValueError("Changed load outcomes")
    result = evaluate(plans["orders"], truth, groups, cfg)
    return dict(
        version="first-miss-results-1",
        protocol=m.PIN,
        schedule=orders,
        measures=forces,
        scores=scores,
        code=digest(Path(__file__)),
        names=plans["names"],
        **result,
    )
