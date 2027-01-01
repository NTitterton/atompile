"""Grade the fixed Split Paths nominations and identify one drawing for a launch test."""

from __future__ import annotations

import math
from collections import Counter

from . import miss_results as labels
from . import split_paths as s

WORST = ("26+", "26-")


def details(name, drawing, job, row):
    loss = job["loss"]
    c, h, _, mass = s.formula(loss)
    carbon = job["carbon_sha256"]
    if (
        not s.valid_hash(carbon)
        or drawing["name"] != name
        or name != "split-" + carbon[:12]
        or drawing["mass_mDa"] != mass
        or drawing["follower_atoms"] != c + h
        or drawing["carbon_sha256"] != carbon
        or s.e.cut.edge.stamp(drawing["removed"]) != carbon
        or any(drawing[k] != job[k] for k in ("removed", "caps", "center_change_A"))
        or row["fallback"] is not False
        or job["k_A2"] is None
    ):
        raise ValueError("Wrong starting geometry or composition")
    summary = s.e.loads.base.reduced(row, mass)
    reasons = labels.labels(row)
    angles = [r["along_mdeg"] for r in row["directions"].values() if r["valid"]]
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in angles):
        raise ValueError("Bad angular deflection")
    margin = min(min(angles) - 20, 40 - max(angles)) if len(angles) == 8 else None
    if margin != summary["margin_mdeg"]:
        raise ValueError("Changed worst signed twist")
    return dict(
        **summary,
        reasons=reasons,
        mass_mDa=mass,
        carbon_sha256=carbon,
        both=all(key in summary["labels"] for key in WORST),
        peak_mdeg=max(angles, default=None),
    )


def selection(table):
    if not table:
        raise ValueError("Missing finalists")

    def order(k):
        item = table[k]
        margin = item["margin_mdeg"]
        tail = (item["mass_mDa"], item["carbon_sha256"])
        if item["passed"]:
            return (0, tail[0], -margin, tail[1])
        return (
            1,
            -item["successes"],
            -item["returned"],
            -item["valid"],
            -margin if margin is not None else math.inf,
            *tail,
        )

    return sorted(table, key=order)


def grade(picks, drawings, results):
    jobs = picks["jobs"]
    groups = [s.key(*x) for x in s.groups()]
    tickets = picks["tickets"]
    if (
        set(jobs) != set(results)
        or set(drawings) != set(results)
        or set(tickets) != set(groups)
        or set(picks["panels"]) != set(groups)
        or any(set(t) != set(s.NOMINEES) for t in tickets.values())
        or set(jobs) != {name for t in tickets.values() for name in t.values()}
    ):
        raise ValueError("Incomplete or unselected set of trials")
    table = {k: details(k, drawings[k], jobs[k], v) for k, v in results.items()}
    errors = {m: [] for m in s.ANCHORS}
    for start, n in s.groups():
        g = s.key(start, n)
        panel = picks["panels"][g]
        for mode, k in tickets[g].items():
            x = panel["choices"][mode]
            r = results[k]
            if (
                jobs[k]["loss"] != n
                or table[k]["carbon_sha256"] != x["carbon_sha256"]
                or panel["mass_mDa"] != table[k]["mass_mDa"]
                or mode == "initial"
                and x["address"][0] != 0
            ):
                raise ValueError("Reassigned ticket")
            estimates = panel["predictions"][mode]
            for tag in s.e.TAGS:
                if estimates["reference"][tag] != r["directions"][tag]["estimate_mdeg"]:
                    raise ValueError("Unmatched reference estimate")
            for q in s.ANCHORS:
                if set(estimates[q]) != set(s.e.TAGS) or any(
                    not math.isfinite(y) for y in estimates[q].values()
                ):
                    raise ValueError("Invalid signed estimate")
                # Use the same set of valid loads (including repeat nominations) for both references.
                errors[q].extend(
                    abs(estimates[q][t] - r["directions"][t]["along_mdeg"])
                    for t in s.e.TAGS
                    if r["directions"][t]["valid"]
                )
    scores = {}
    for method in s.NOMINEES:
        names = [tickets[g][method] for g in groups]
        items = [table[k] for k in names]
        scores[method] = dict(
            wheels=names,
            distinct=len(set(names)),
            successes=[r["successes"] for r in items],
            signed=sum(r["successes"] for r in items),
            both=sum(r["both"] for r in items),
            all_eight=sum(r["passed"] for r in items),
            returned=sum(r["returned"] for r in items),
            valid=sum(r["valid"] for r in items),
        )
    comparisons = {}
    parent = scores["parent"]
    for baseline in ("reference", "initial"):
        v = scores[baseline]
        diff = [a - b for a, b in zip(parent["successes"], v["successes"], strict=True)]
        comparisons[baseline] = dict(
            differences=diff,
            change=sum(diff),
            gains=sum(x > 0 for x in diff),
            losses=sum(x < 0 for x in diff),
            same=sum(a == b for a, b in zip(parent["wheels"], v["wheels"], strict=True)),
        )
    order = selection(table)
    return dict(
        primary=parent["all_eight"] > 0,
        groups=groups,
        by_design=table,
        distinct=len(table),
        signed_tests=8 * len(table),
        causes=dict(Counter(x for y in table.values() for x in y["reasons"])),
        both=sorted(k for k, v in table.items() if v["both"]),
        all_eight=sorted(k for k, v in table.items() if v["passed"]),
        scores=scores,
        comparisons=comparisons,
        error_count=len(errors["parent"]),
        mae_mdeg={q: math.fsum(x) / len(x) if x else None for q, x in errors.items()},
        order=order,
        selected=order[0],
        diagnostic=not table[order[0]]["passed"],
    )
