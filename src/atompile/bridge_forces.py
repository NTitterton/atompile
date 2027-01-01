"""Evaluate the locked first-shot and eight-solve bridge proposals under eight static loads."""

from __future__ import annotations

from . import bridge_screen as screen
from . import cut_load_test as force

b, s = screen.b, screen.s


def prepare(doc):
    """Reconstruct the 30 method-level tickets and deduplicate only identical programs."""
    jobs = doc["force_jobs"]
    promised = set()
    tickets = {}
    if set(doc["by_carbon"]) != {str(k) for k in b.LEVELS}:
        raise ValueError("Wrong mass levels")
    for k in b.LEVELS:
        x = doc["by_carbon"][str(k)]
        plans = screen.nominate(k, x["shortlists"])
        if (
            plans != x["force"]
            or x["mass_mDa"] != b.MASSES[k]
            or x["carbon"] != k
            or any(name not in jobs or jobs[name]["level"] != k for name in plans.values())
        ):
            raise ValueError("Changed force nominations")
        promised.update(plans.values())
        tickets[str(k)] = plans
    if doc["primary"] != tickets["24"]["league"] or promised != set(jobs):
        raise ValueError("Missing or extra force ticket")
    if len({job["carbon_sha256"] for job in jobs.values()}) != len(jobs):
        raise ValueError("Duplicate wheel")
    for key, job in jobs.items():
        if (
            key != job["name"]
            or key != screen.identifier(job["level"], job["index"])
            or job["status"] != "eligible"
            or len(job["paths"]) != 8
        ):
            raise ValueError("Wrong drawing or ID")
    return tickets


def grade(doc, drawings, measurements):
    tickets = prepare(doc)
    jobs = doc["force_jobs"]
    if set(drawings) != set(jobs) or set(measurements) != set(jobs):
        raise ValueError("Unmeasured force proposal")
    cases = {}
    differences = {}
    for k, job in jobs.items():
        m = b.MASSES[job["level"]]
        drawing, r = drawings[k], measurements[k]
        if (
            drawing["paths"] != job["paths"]
            or drawing["carbon_sha256"] != job["carbon_sha256"]
            or drawing["mass_mDa"] != m
            or type(r["valid"]) is not int
            or sum(v["valid"] for v in r["directions"].values()) != r["valid"]
            or any(t["passed"] and not t["valid"] for t in r["directions"].values())
        ):
            raise ValueError("Different proposal, mass or inconsistent forces")
        cases[k] = dict(wheel=k, **force.base.reduced(r, m))
        margin = job["margin"]
        prediction = None if margin is None else bool(margin >= 0)
        differences[k] = dict(
            forecast_in_band=prediction,
            forecast_margin=margin,
            passed=r["passed"],
            successes=r["successes"],
            valid=r["valid"],
            returned=r["returned"],
        )
    assigned = {
        carbon: {method: cases[k] for method, k in methods.items()}
        for carbon, methods in tickets.items()
    }
    passed = sorted(k for k, r in cases.items() if r["passed"])
    lightest = min((drawings[k]["mass_mDa"] for k in passed), default=None)
    return dict(
        primary=cases[doc["primary"]]["passed"],
        primary_wheel=doc["primary"],
        distinct=len(jobs),
        tickets=sum(len(v) for v in tickets.values()),
        directions=8 * len(jobs),
        valid=sum(x["valid"] for x in cases.values()),
        successes=sum(x["successes"] for x in cases.values()),
        returned=sum(x["returned"] for x in cases.values()),
        passes=passed,
        forecast=differences,
        minimum_mDa=lightest,
        lightest=sorted(k for k in passed if drawings[k]["mass_mDa"] == lightest),
        by_carbon=assigned,
    )
