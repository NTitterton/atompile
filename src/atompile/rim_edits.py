"""Rebuild all Reinforce menus, exact move choices and mass budgets on a CPU."""

from __future__ import annotations

import json

from . import reinforce as policy
from . import rim_responses as api
from .shim_results import rows

PHASES = ("exchange", *policy.LANES)


def proposal(row):
    return dict(
        carbon_sha256=row["end"],
        error=row["error"],
        score_A2=row["child_A2"],
        move=dict(
            remove=row["remove"],
            fill=row["fill"],
            added_mDa=row["added_mDa"],
            estimate_A2=row["estimate_A2"],
        ),
    )


def restore(cfg, parents, steps, options):
    """One menu per attempted step, including the last when nothing improved."""
    data = {}
    for parent in parents:
        name = parent["name"]
        if name in data or cfg["parents"].get(name) != parent["carbon_sha256"]:
            raise ValueError("Unexpected or duplicate initial design")
        body = {key: parent[key] for key in ("carbon_sha256", "body_carbons", "counts", "pair_mDa")}
        data[name] = dict(start=body, spring_A2=parent["spring_A2"], **{k: [] for k in PHASES})
    total = 0
    for step in steps:
        name = step["name"]
        phase = step["phase"]
        if (
            name not in data
            or phase not in PHASES
            or type(step["index"]) is not int
            or step["index"] != len(data[name][phase])
            or type(step["solves"]) is not int
            or step["solves"] < 0
            or step["offset"] != total
            or type(step["offset"]) is not int
        ):
            raise ValueError("Unordered, repeated or missing step")
        choices = options[total : total + step["solves"]]
        if len(choices) != step["solves"]:
            raise ValueError("Missing candidate")
        for i, item in enumerate(choices):
            if (
                item["index"] != i
                or type(item["index"]) is not int
                or type(item["selected"]) is not bool
                or item["selected"] != (i == step["winner"])
                or any(item[k] != step[k] for k in ("name", "phase", "start"))
                or item["step"] != step["index"]
            ):
                raise ValueError("Wrong proposal association")
        total += len(choices)
        data[name][phase].append(
            dict(
                start=step["start"],
                spring_A2=step["spring_A2"],
                winner=step["winner"],
                menu=json.loads(step["inventory_json"]),
                solves=[proposal(item) for item in choices],
            )
        )
    if total != len(options):
        raise ValueError("Extra candidate")
    result = policy.nominees(cfg, data)
    return data, result


def search(db):
    """Recover choices and their censoring rules from the small tables alone."""
    cfg = api.conditions(db)["reinforce"]
    parents, steps, options = [
        list(rows(db, name, "search")) for name in ("parents", "steps", "proposals")
    ]
    data, plan = restore(cfg, parents, steps, options)
    (lineage,) = rows(db, "history", "search")
    if policy.fingerprint(data) != lineage["history_sha256"] or plan != json.loads(
        lineage["nominees_json"]
    ):
        raise ValueError("Changed search or winners")
    return data, plan


def scores(db):
    """Grade the 18 nominations at the original travel limit and rebuild all slots."""
    _, plan = search(db)
    rules = api.conditions(db)
    results = {}
    for t in api.trials(db, "reinforce"):
        key = t["id"]
        body = plan["finalists"][key]["body"]
        if any(t[k] != body[k] for k in ("body_carbons", "carbon_sha256", "pair_mDa")):
            raise ValueError("Different measured body")
        records = list(api.e.subset(db, "readings", t))
        value = api.grade(t, records, rules)
        if value != json.loads(t["result_json"]):
            raise ValueError("Different cycle assessment")
        results[key] = value
    return policy.standings(plan, results)
