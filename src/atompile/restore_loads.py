"""Score every promised shortlist, retaining failures and shared nominations."""

from __future__ import annotations

from itertools import combinations

from . import cut_load_test as earlier
from . import restore_players as players

r = players.r


def walk(keys, measures):
    values = [measures[k] for k in keys]
    passed = [i + 1 for i, row in enumerate(values) if row["passed"]]
    most = max(v["successes"] for v in values)
    return dict(
        tries=len(keys),
        best=most,
        leaders=[k for k in keys if measures[k]["successes"] == most],
        passes=len(passed),
        first=passed[0] if passed else None,
    )


def select(players_by_method):
    if set(players_by_method) != set(players.PLAYERS):
        raise ValueError("Different design methods")
    jobs = set()
    for method, d in players_by_method.items():
        keys = d["shortlist"]
        if len(set(keys)) != 32 or len(keys) != 32 or d["first"] != keys[0]:
            raise ValueError("Changed shortlist")
        jobs.add(keys[0])
        if method in ("league", "prior", "springs"):
            if d["four"] != keys[:4]:
                raise ValueError("Changed budget")
            jobs.update(d["four"])
        elif "four" in d:
            raise ValueError("Unexpected budget")
        if method in ("league", "prior", "unrounded"):
            rank = d["rank"]
            if type(rank) is not int or not 1 <= rank <= 32 or d["refined"] != keys[rank - 1]:
                raise ValueError("Refinement outside shortlist")
            jobs.add(d["refined"])
        elif "refined" in d:
            raise ValueError("Unexpected refinement")
    return jobs


def grade(picks, drawings, measurements):
    jobs = picks["jobs"]
    chosen = picks["players"]
    if set(jobs) != select(chosen) or set(drawings) != set(jobs) or set(measurements) != set(jobs):
        raise ValueError("Omitted or extra trial")
    records = {}
    for key, job in jobs.items():
        design = drawings[key]
        result = measurements[key]
        if (
            players.name(job["paths"]) != key
            or design["paths"] != job["paths"]
            or design["carbon_sha256"] != job["carbon_sha256"]
            or design["mass_mDa"] != r.MASS
            or type(result["valid"]) is not int
            or sum(v["valid"] for v in result["directions"].values()) != result["valid"]
        ):
            raise ValueError("Different geometry, mass or valid count")
        row = earlier.base.reduced(result, r.MASS)
        if any(t["passed"] and not t["valid"] for t in result["directions"].values()):
            raise ValueError("Pass without a resolved load")
        records[key] = row
    one = {k: dict(wheel=v["first"], **records[v["first"]]) for k, v in chosen.items()}
    refined = {
        k: dict(wheel=v["refined"], rank=v["rank"], **records[v["refined"]])
        for k, v in chosen.items()
        if "refined" in v
    }
    budgets = {
        k: {str(n): walk(v["four"][:n], records) for n in (1, 4)}
        for k, v in chosen.items()
        if "four" in v
    }
    matches = {
        f"{a}/{b}": {
            str(n): len(set(chosen[a]["shortlist"][:n]) & set(chosen[b]["shortlist"][:n]))
            for n in (1, 4, 32)
        }
        for a, b in combinations(("league", "prior", "unrounded", "springs"), 2)
    }
    by_design = {
        k: dict(
            first=sorted(m for m, v in one.items() if v["wheel"] == k),
            refined=sorted(m for m, v in refined.items() if v["wheel"] == k),
            ranks={m: v["four"].index(k) + 1 for m, v in chosen.items() if k in v.get("four", [])},
        )
        for k in jobs
    }
    if any(not any(d.values()) for d in by_design.values()):
        raise ValueError("Unclaimed measurement")
    return dict(
        primary=one["league"]["passed"],
        qualifying=sorted(k for k, v in records.items() if v["passed"]),
        distinct=len(records),
        directions=8 * len(records),
        resolved=sum(row["valid"] for row in records.values()),
        successes=sum(row["successes"] for row in records.values()),
        returned=sum(row["returned"] for row in records.values()),
        one=one,
        refined=refined,
        budgets=budgets,
        overlap=matches,
        by_design=by_design,
    )
