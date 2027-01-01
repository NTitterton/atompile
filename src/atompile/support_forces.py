"""All options on both drafts of the first two test pairs at the registered torque."""

from __future__ import annotations

from . import restore_loads as run
from . import support_results as study

p = study.p
N = 4


def selection(test, rows):
    panel = test[:N]
    if len(panel) != N:
        raise ValueError("Need two complete pairs")
    eligible = {tuple(r["paths"]): r for r in rows if r["status"] == "eligible"}
    jobs = {}
    for i, q in enumerate(panel):
        if (
            q["id"] != f"test-{i // 2:03d}-{i % 2}"
            or p.part(q["removed"]) != "test"
            or q["menu"] != panel[i ^ 1]["menu"]
            or len(set(q["menu"])) != 4
        ):
            raise ValueError("Wrong support test panel")
        for j, k in enumerate(q["menu"]):
            action = q["removed"] + [k]
            if tuple(action) not in eligible:
                raise ValueError("Unavailable test geometry")
            name = run.players.name(action)
            body = eligible[tuple(action)]
            jobs[name] = dict(
                paths=action,
                carbon_sha256=body["carbon_sha256"],
                layout=q["id"],
                option=j,
                restoration=k,
            )
    if len(jobs) != 4 * N or len({v["carbon_sha256"] for v in jobs.values()}) != 4 * N:
        raise ValueError("Repeated drawing")
    return jobs


def grade(test, votes, jobs, drawings, results):
    if (
        len(jobs) != 4 * N
        or set(drawings) != set(jobs)
        or set(results) != set(jobs)
        or set(votes["restoration"]) != set(study.g.DESIGN)
        or set(votes["diameter"]) != set(study.g.CHALLENGE)
        or votes["order"] != [r["id"] for r in test]
    ):
        raise ValueError("Different panel or decision order")
    measures = {}
    for name, row in jobs.items():
        item = results[name]
        d = drawings[name]
        if (
            row["paths"] != d["paths"]
            or name != run.players.name(row["paths"])
            or row["carbon_sha256"] != d["carbon_sha256"]
            or d["mass_mDa"] != run.r.MASS
            or type(item["valid"]) is not int
            or item["valid"] != sum(t["valid"] for t in item["directions"].values())
            or any(t["passed"] and not t["valid"] for t in item["directions"].values())
        ):
            raise ValueError("Different geometry or inconsistent load status")
        measures[name] = run.earlier.base.reduced(item, run.r.MASS)
    wheel = {}
    for q in test[:N]:
        names = {}
        for j, k in enumerate(q["menu"]):
            name = run.players.name(q["removed"] + [k])
            r = jobs[name]
            if r["layout"] != q["id"] or r["option"] != j or r["restoration"] != k:
                raise ValueError("Wrong restoration label")
            names[k] = name
        wheel[q["id"]] = names

    def counts(names):
        subset = [measures[k] for k in names]
        return dict(
            drawings=len(names),
            all_eight=sum(x["passed"] for x in subset),
            signed=8 * len(names),
            passed=sum(x["successes"] for x in subset),
            returned=sum(x["returned"] for x in subset),
            valid=sum(x["valid"] for x in subset),
        )

    design = {}
    for k, picks in votes["restoration"].items():
        if len(picks) != len(test):
            raise ValueError("Incomplete choices")
        chosen = [wheel[q["id"]][x] for q, x in zip(test[:N], picks[:N], strict=True)]
        design[k] = dict(wheels=chosen, **counts(chosen))
    challenge = {}
    for k, choices in votes["diameter"].items():
        if len(choices) != len(test):
            raise ValueError("Incomplete challenges")
        exposed = []
        for q, directions in zip(test[:N], choices[:N], strict=True):
            for x, axis in zip(q["menu"], directions, strict=True):
                if type(axis) is not int or not 0 <= axis < 4:
                    raise ValueError("Unknown diameter")
                key = wheel[q["id"]][x]
                success = measures[key]["labels"]
                if not all(p.AXES[axis] + s in success for s in ("+", "-")):
                    exposed.append(key)
        challenge[k] = dict(revealed=len(exposed), wheels=exposed)
    summary = counts(sorted(jobs))
    return dict(
        totals=summary,
        qualifying=sorted(k for k, v in measures.items() if v["passed"]),
        available=sum(
            any(measures[k]["passed"] for k in names.values()) for names in wheel.values()
        ),
        failures=summary["drawings"] - summary["all_eight"],
        repair=design,
        challenge=challenge,
    )
