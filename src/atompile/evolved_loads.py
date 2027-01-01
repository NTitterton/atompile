"""Compare the fixed finalist tickets on complete, independently started force tests."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import evolved_players as vote
from . import miss_results as labels

e = vote.e
base = e.loads.base


def originals():
    name = "reports/four-cuts.json"
    data = e.read(Path(name), e.plan()["sources"][name], 12_000_000)
    if data["nominal_pN_nm"] != e.cut.TORQUE or data["states"] != data["repeated"]:
        raise ValueError("Need the original force records")
    return {k: base.reduced(data["results"][k], e.MASS) for k in e.STARTS}


def allocations(ballot):
    jobs = ballot["jobs"]
    tickets = ballot["tickets"]
    if (
        set(tickets) != set(e.STARTS)
        or any(set(v) != set(e.METHODS) for v in tickets.values())
        or set(jobs) != {x for v in tickets.values() for x in v.values()}
        or any(v["margin"] not in {v[k] for k in e.ARMS} for v in tickets.values())
        or any(v["name"] != k for k, v in jobs.items())
        or not 1 <= len(jobs) <= 24
        or len({v["carbon_sha256"] for v in jobs.values()}) != len(jobs)
    ):
        raise ValueError("Different or duplicated force nominations")
    return tickets, jobs


def outcome(name, drawing, job, result):
    x = job["inputs"]
    angles = {k: v["estimate_mdeg"] for k, v in result["directions"].items()}
    if (
        drawing["name"] != name
        or drawing["mass_mDa"] != e.MASS
        or x["mass_mDa"] != e.MASS
        or drawing["carbon_sha256"] != job["carbon_sha256"]
        or e.cut.edge.stamp(drawing["removed"]) != drawing["carbon_sha256"]
        or not job["novel"]
        or drawing["novel"] != job["novel"]
        or drawing["caps"] != job["caps"]
        or drawing["center_change_A"] != job["center_change_A"]
        or result["fallback"] is not False
        or vote.p.features(e.MASS, e.cut.TORQUE, angles) != x
    ):
        raise ValueError("Mismatch in geometry or spring forecast")
    item = base.reduced(result, e.MASS)
    reason = labels.labels(result)
    return dict(
        **item,
        reasons=reason,
        peak_mdeg=result["maximum_mdeg"],
        forecast_margin=job["margin"],
        forecast_in_band=job["margin"] >= 0,
    )


def grade(picks, drawings, results):
    tickets, jobs = allocations(picks)
    if set(jobs) != set(drawings) or set(jobs) != set(results):
        raise ValueError("Missing finalist or unsolicited load result")
    stock = e.stock()
    if any(stock.witness(drawings[k]["removed"]) != v["novel"] for k, v in jobs.items()):
        raise ValueError("Candidate has no verified exposure")
    history = originals()
    measured = {k: outcome(k, drawings[k], v, results[k]) for k, v in jobs.items()}
    changes = {}
    for root, v in tickets.items():
        changes[root] = {}
        for arm, k in v.items():
            after = measured[k]
            changes[root][arm] = dict(wheel=k, **base.contrast(history[root], after))
    scores = {}
    for arm in e.METHODS:
        keys = [tickets[root][arm] for root in e.STARTS]
        entries = [measured[k] for k in keys]
        scores[arm] = dict(
            wheels=keys,
            distinct=len(set(keys)),
            all_eight=sum(v["passed"] for v in entries),
            signed=sum(v["successes"] for v in entries),
            returned=sum(v["returned"] for v in entries),
            valid=sum(v["valid"] for v in entries),
            improved=sum(v[arm]["delta"] > 0 for v in changes.values()),
            worse=sum(v[arm]["delta"] < 0 for v in changes.values()),
            delta=sum(v[arm]["delta"] for v in changes.values()),
        )
    difference = [
        changes[root]["league"]["delta"] - changes[root]["margin"]["delta"] for root in e.STARTS
    ]
    if sum(difference) != scores["league"]["signed"] - scores["margin"]["signed"]:
        raise ValueError("Inconsistent paired comparison")
    by_design = {
        k: [
            dict(start=root, method=arm)
            for root, row in sorted(tickets.items())
            for arm, name in sorted(row.items())
            if name == k
        ]
        for k in jobs
    }
    if sum(map(len, by_design.values())) != 28 or any(not v for v in by_design.values()):
        raise ValueError("Unassigned entry")
    return dict(
        primary=scores["league"]["all_eight"] > 0,
        contrast=sum(difference),
        difference=difference,
        same=sum(v["league"] == v["margin"] for v in tickets.values()),
        scores=scores,
        parents=history,
        changes=changes,
        distinct=len(jobs),
        directions=8 * len(jobs),
        causes=dict(Counter(q for row in measured.values() for q in row["reasons"])),
        all_eight=sorted(k for k, v in measured.items() if v["passed"]),
        observed=measured,
        by_design=by_design,
    )
