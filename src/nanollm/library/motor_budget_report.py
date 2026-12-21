"""Compare sealed motor proposals under paired, two-cycle perturbations."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from atompile.integrated import same as same
from nanollm.synthesis.space import Request

from . import analysis, motor_analysis, motor_budget

ARMS = ["fixed", *(name + k for name in motor_budget.RANKS for k in ("1", "4"))]


def results(tests):
    if len(tests) != 4 or any(
        t["admissible"] != (not t["failures"]) or (not t["admissible"] and t["credit"] != 0)
        for t in tests
    ):
        raise ValueError("Expected four drives with failures at zero")
    return dict(
        credit=math.fsum(t["credit"] for t in tests) / 4,
        passed=sum(t["admissible"] for t in tests) / 4,
        whole=float(all(t["admissible"] for t in tests)),
        delivery=math.fsum(t["delivery_fraction"] for t in tests if t["admissible"]) / 4,
    )


def aggregate(p, trials, values):
    names = p["conditions"]
    peaks = [t["peak_reaction_nn"] for panel in trials for t in panel if t["status"] != "unseated"]
    faults = Counter(reason for panel in trials for t in panel for reason in t["failures"])
    return dict(
        requests=len(trials),
        passes=int(4 * sum(values["passed"])),
        all_four=int(sum(values["whole"])),
        credit=float(values["credit"].mean()),
        delivery_zero=float(values["delivery"].mean()),
        failures=dict(faults),
        seated=len(peaks),
        mean_peak_nn=math.fsum(peaks) / len(peaks) if peaks else None,
        duty_passes={
            name: sum(group[j]["admissible"] for group in trials) for j, name in enumerate(names)
        },
    )


def group(p, rows, choices, panels, indices, *, estimates):
    reqs = [Request.read(rows[i]["request"]) for i in indices]
    boards = [dict(index=i, trials=panels[i]) for i in indices]
    totals, changes, vectors = {}, {}, {}
    for name in ARMS:
        trials = [panels[i][choices[i]["actions"][name]] for i in indices]
        per_window = [results(q) for q in trials]
        v = {k: np.array([row[k] for row in per_window]) for k in per_window[0]}
        vectors[name] = v
        totals[name] = aggregate(p, trials, v)
    for name in motor_budget.RANKS:
        changes[name] = sum(
            choices[i]["actions"][name + "1"] != choices[i]["actions"][name + "4"] for i in indices
        )
    report = dict(
        windows=len(indices), conditions=4 * len(indices), changed=changes, policies=totals
    )
    if estimates:
        sample = analysis.samples(p, reqs)
        paired = {}
        for a, b in p["contrasts"]:
            x, y = vectors[a], vectors[b]
            comparison = {
                k: analysis.contrast(x[k], y[k], sample, p["bootstrap"]["interval"]) for k in x
            }
            comparison["common"] = motor_analysis.common(boards, choices, a, b)
            paired[a + "-" + b] = comparison
        report["paired"] = paired
    return report


def repeats(p, base, refine, choices):
    target = [i for i in base if i % p["refine"]["stride"] == p["refine"]["slot"]]
    if set(target) != set(refine) or any(base[i].keys() != refine[i].keys() for i in target):
        raise ValueError("Refinement covers different programs or requests")

    def compare(pairs):
        counts = Counter((a["admissible"], b["admissible"]) for a, b in pairs)
        return dict(
            n=len(pairs),
            gains=counts[False, True],
            losses=counts[True, False],
            credit_change=math.fsum(b["credit"] - a["credit"] for a, b in pairs) / len(pairs),
        )

    def matched(i, k):
        return zip(base[i][k], refine[i][k], strict=True)

    all_choices = [pair for i in target for k in base[i] for pair in matched(i, k)]
    return dict(
        programs=compare(all_choices),
        policies={
            name: compare(
                [pair for i in target for pair in matched(i, choices[i]["actions"][name])]
            )
            for name in ARMS
        },
    )


def summarize(data):
    p, rows, choices = data["plan"], data["rows"], data["choices"]
    screen, base, refine = (data["panels"][k] for k in ("screen", "test", "refine"))
    if (
        len(rows) != 128
        or len(choices) != 128
        or set(screen) != set(range(128))
        or set(base) != set(screen)
    ):
        raise ValueError("Incomplete operating test")
    orders = {}
    for i, row in enumerate(rows):
        orders.setdefault(row["request"]["window"]["pair"], []).append(i)
        actions = choices[i]["actions"]
        scores = {k: s[0]["utility"] for k, s in screen[i].items()}
        if (
            row["index"] != i
            or choices[i]["index"] != i
            or motor_budget.select(p, row, scores) != actions
            or set(base[i]) != set(actions.values())
            or any(len(s) != 1 for s in screen[i].values())
        ):
            raise ValueError("Test does not correspond to the sealed choices")
    if set(orders) != {"S8-S8", "S8-S16", "S16-S16", "S16-S8"} or any(
        len(g) != 32 for g in orders.values()
    ):
        raise ValueError("Incomplete gear groups")
    reverse = orders["S16-S8"]
    familiar = [i for i in base if i not in reverse]
    primary = group(p, rows, choices, base, familiar, estimates=True)
    return dict(
        plan=p,
        choices_sha256=data["seal"],
        totals=data["totals"],
        primary=primary["paired"]["league4-league1"]["credit"],
        familiar=primary,
        reversed=group(p, rows, choices, base, reverse, estimates=True),
        by_pair={
            name: group(p, rows, choices, base, indices, estimates=False)
            for name, indices in orders.items()
            if name != "S16-S8"
        },
        refinement=repeats(p, base, refine, choices),
    )
