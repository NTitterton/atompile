"""Grade the frozen Second Split nominations and identify one drawing for a launch test."""

from __future__ import annotations

import math
from collections import Counter

from . import miss_results as labels
from . import second_ballot as contest
from . import second_split as s
from . import split_loads as prior

WORST = prior.WORST
selection = prior.selection


def panel(plan, picks):
    questions, vote = contest.locked(plan, picks)
    pin = questions["search"]
    report = s.locked(pin)
    if vote["sources"]["search"] != pin or vote["sources"]["menus"] != report["menus"]:
        raise ValueError("Disconnected shortlist")
    for k, case in vote["jobs"].items():
        if contest.profile(report, k) != case:
            raise ValueError("Changed nominee")
    return dict(
        plan=plan,
        picks=picks,
        controls=vote["controls"],
        menus=report["menus"],
        search=pin,
        source=report["source"],
        jobs={k: report["jobs"][k] for k in vote["jobs"]},
        tickets=vote["tickets"],
    )


def details(name, drawing, job, row):
    loss = job["loss"]
    c, h, _, mass = s.formula(loss)
    carbon = job["carbon_sha256"]
    if (
        not s.valid_hash(carbon)
        or drawing["name"] != name
        or name != "second-" + carbon[:12]
        or drawing["mass_mDa"] != mass
        or job["mass_mDa"] != mass
        or drawing["follower_atoms"] != c + h
        or drawing["carbon_sha256"] != carbon
        or s.e.cut.edge.stamp(drawing["removed"]) != carbon
        or any(drawing[k] != job[k] for k in ("removed", "caps", "center_change_A"))
        or row["fallback"] is not False
        or job["k_A2"] is None
        or set(job["angles_mdeg"]) != set(s.e.TAGS)
        or job["removed"] != sorted(set(job["removed"]))
        or job["novel"] != drawing["novel"]
        or not job["novel"]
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


def grade(picks, drawings, results):
    jobs = picks["jobs"]
    groups = [s.key(*x) for x in s.groups()]
    tickets = picks["tickets"]
    if (
        set(jobs) != set(results)
        or set(drawings) != set(results)
        or set(tickets) != set(groups)
        or any(set(t) != set(contest.METHODS) for t in tickets.values())
        or set(jobs) != {name for t in tickets.values() for name in t.values()}
    ):
        raise ValueError("Incomplete or unselected set of trials")
    table = {k: details(k, drawings[k], jobs[k], v) for k, v in results.items()}

    errors = []
    for name, job in jobs.items():
        for tag in s.e.TAGS:
            estimate = job["angles_mdeg"][tag]
            target = results[name]["directions"][tag]
            # Service records normalize the estimate to 1,000 pN nm first.
            if (
                not math.isfinite(estimate)
                or estimate * 1000 / 1070 * 1070 / 1000 != target["estimate_mdeg"]
            ):
                raise ValueError("Changed prediction or signed torque")
            if target["valid"]:
                errors.append(abs(target["along_mdeg"] - estimate))
    for root, loss in s.groups():
        t = tickets[s.key(root, loss)]
        if jobs[t["initial"]]["visit"][0] != 0 or any(jobs[k]["loss"] != loss for k in t.values()):
            raise ValueError("Reassigned ticket")
    scores = {}
    for method in contest.METHODS:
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
    league = scores["league"]
    for baseline in contest.METHODS:
        if baseline == "league":
            continue
        v = scores[baseline]
        diff = [a - b for a, b in zip(league["successes"], v["successes"], strict=True)]
        comparisons[baseline] = dict(
            differences=diff,
            change=sum(diff),
            gains=sum(x > 0 for x in diff),
            losses=sum(x < 0 for x in diff),
            same=sum(a == b for a, b in zip(league["wheels"], v["wheels"], strict=True)),
        )
    order = selection(table)
    return dict(
        primary=league["all_eight"] > 0,
        groups=groups,
        by_design=table,
        distinct=len(table),
        signed_tests=8 * len(table),
        causes=dict(Counter(x for y in table.values() for x in y["reasons"])),
        both=sorted(k for k, v in table.items() if v["both"]),
        all_eight=sorted(k for k, v in table.items() if v["passed"]),
        scores=scores,
        comparisons=comparisons,
        error_count=len(errors),
        mae_mdeg=math.fsum(errors) / len(errors) if errors else None,
        order=order,
        selected=order[0],
        diagnostic=not table[order[0]]["passed"],
    )
