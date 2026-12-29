"""Grade the two repaired pairs with the same compliance rules as their parents."""

from __future__ import annotations

from collections import Counter

from . import compliance as c
from . import regrow as m

SEEDS = m.policies.SEEDS
LEARNED = m.policies.LEARNED
POLICIES = ("base", *LEARNED, *m.RULES)
STATES = ("passed", "failed", "unresolved")


def assess(cfg, trial):
    """Never give credit for an unfinished or numerically unresolved cycle."""
    rows = trial["readings"]
    if trial["failure"] is None:
        return c.assess(cfg, rows)
    if not trial["failure"] or not 0 <= len(rows) < len(cfg["load_pN_nm"]):
        raise ValueError("Bad failed probe")
    if any(
        row["index"] != i or row["load_pN_nm"] != cfg["load_pN_nm"][i] for i, row in enumerate(rows)
    ):
        raise ValueError("Unexpected interrupted schedule")
    return dict(
        status="unresolved",
        invalid=[[len(rows), trial["failure"]]],
        failed=[],
        loaded_mdeg=[],
        return_mdeg=[],
        return_site_A=[],
    )


def lineups(method):
    if method not in POLICIES:
        raise ValueError("Unknown Regrow method")
    return [f"{seed}-{method}" for seed in SEEDS] if method in LEARNED else [method]


def final_results(choices, grades):
    """Join the 30 trial paths to one reading per distinct final drawing."""
    paths = choices["paths"]
    bodies = choices["finalists"]
    if set(grades) != set(bodies) or set(paths) != {f"{k}.{p}" for k in m.STARTS for p in m.ALL}:
        raise ValueError("Incomplete submissions")
    rows = {}
    for stamp, v in bodies.items():
        g = grades[stamp]
        body = v["body"]
        if g["status"] not in STATES or body["carbon_sha256"] != stamp or not v["policies"]:
            raise ValueError("Invalid grade or identity")
        for player in v["policies"]:
            key = v["source"] + "." + player
            if key not in paths or key in rows:
                raise ValueError("Unknown or repeated trial")
            d = paths[key]
            if (
                d["source"] != v["source"]
                or d["policy"] != player
                or d["carbon_sha256"] != stamp
                or body["pair_mDa"] != d["pair_mDa"]
                or d["candidate_solves"] + d["unused"] != m.BUDGET
            ):
                raise ValueError("Different allocation or drawing")
            measured = g["status"] != "unresolved"
            angles = g["loaded_mdeg"]
            if measured and len(angles) != 4:
                raise ValueError("Incomplete responses")
            rows[key] = dict(
                carbon_sha256=stamp,
                source=v["source"],
                policy=player,
                pair_mDa=d["pair_mDa"],
                change_ppm=c.number(d["change_ppm"]),
                status=g["status"],
                accepted=d["accepted"],
                minimum_mdeg=min(angles) if measured else None,
                maximum_mdeg=max(angles) if measured else None,
            )
    if set(rows) != set(paths):
        raise ValueError("Missing path")
    return rows


def score(rows, method, parents=m.STARTS):
    trials = [rows[f"{k}.{p}"] for k in parents for p in lineups(method)]
    counts = Counter(q["status"] for q in trials)
    n = len(trials)
    return dict(
        trials=n,
        distinct=len({q["carbon_sha256"] for q in trials}),
        **{k: counts[k] for k in STATES},
        fraction=counts["passed"] / n,
        mean_accepted=sum(q["accepted"] for q in trials) / n,
        mean_spring_change_ppm=sum(q["change_ppm"] for q in trials) / n,
    )


def contrast(rows, control):
    """Use the same seed in each learned comparison."""
    if control not in ("supervised", "direct"):
        raise ValueError("Unknown comparison")
    groups = {}
    runs = Counter()
    counts = Counter()
    for k in m.STARTS:
        z = []
        for seed in SEEDS:
            a, b = [int(rows[f"{k}.{seed}-{v}"]["status"] == "passed") for v in ("league", control)]
            counts[
                "both" if a * b else "league_only" if a else "control_only" if b else "neither"
            ] += 1
            runs[str(seed)] += a - b
            z.append(a - b)
        groups[k] = dict(differences=z, mean=sum(z) / len(z))
    return dict(
        control=control,
        difference=sum(runs.values()) / (len(m.STARTS) * len(SEEDS)),
        by_seed={k: v / len(m.STARTS) for k, v in runs.items()},
        by_parent=groups,
        joint={k: counts[k] for k in ("both", "league_only", "control_only", "neither")},
    )


def grade(choices, grades):
    rows = final_results(choices, grades)
    passed = sorted(k for k, g in grades.items() if g["status"] == "passed")
    masses = {k: choices["finalists"][k]["body"]["pair_mDa"] for k in passed}
    best = min(masses.values()) if masses else None
    return dict(
        distinct=len(grades),
        status=dict(sorted(Counter(g["status"] for g in grades.values()).items())),
        lightest_mDa=best,
        lightest=[k for k in passed if masses[k] == best],
        paths=rows,
        scores={p: score(rows, p) for p in POLICIES},
        by_parent={k: {p: score(rows, p, [k]) for p in POLICIES} for k in m.STARTS},
        primary=contrast(rows, "supervised"),
        reward=contrast(rows, "direct"),
    )
