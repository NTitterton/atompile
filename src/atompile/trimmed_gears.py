"""Reconstruct the two trimming paths and compare them with mass-matched controls."""

from __future__ import annotations

import json
from collections import Counter

from . import edge_results as result
from . import load_tables as joined
from . import rim_limits as old

e = result.e
NAME = "trimmed-gears"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    opposed="opposed-loads-plan",
    paths="load-paths-plan",
    prior="load-paths",
    trim="edge-trimming-plan",
)
COUNTS = dict(
    rotors=dict(geometry=19),
    plans=dict(settings=len(PLANS)),
    heritage=dict(free=1152),
    cuts=dict(weakest=1252, mean=1352),
    trials=dict(followup=12),
    loads=dict(followup=120),
)


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNTS, {"followup": 252})


def plans(db):
    docs, pins = joined.documents(db, PLANS)
    if (
        docs["paths"]["parent"] != pins["opposed"]
        or docs["prior"]["plan"] != pins["paths"]
        or docs["trim"]["parent"] != pins["paths"]
        or docs["trim"]["previous"] != pins["prior"]
    ):
        raise ValueError("Changed comparison baseline")
    result.validate(docs["trim"], docs["paths"])
    return docs, pins


def proposals(db, policy):
    """Group each offered chain by step. Retain rejected cuts without inventing a stiffness."""
    if policy not in e.PLANS:
        raise ValueError("Unknown path")
    steps = []
    for r in joined.rows(db, "cuts", policy):
        index = r["step"]
        if index == len(steps):
            steps.append(dict(step=index, before=r["before"], options=[], pick=None))
        if not steps or type(index) is not int or index != len(steps) - 1:
            raise ValueError("Missing or repeated step")
        step = steps[-1]
        i = r["option"]
        if (
            r["before"] != step["before"]
            or type(i) is not int
            or i != len(step["options"])
            or r["saving_mDa"] != e.saved(r["chain"])
            or type(r["selected"]) is not bool
        ):
            raise ValueError("Changed option, order or mass")
        option = dict(chain=r["chain"], status=r["status"])
        if option["status"] == "measured":
            option.update(caps=r["caps"], k_A2=r["k_A2"])
        elif r["caps"] is not None or r["k_A2"] is not None:
            raise ValueError("Score on a rejected option")
        if r["selected"]:
            if step["pick"] is not None or option["status"] != "measured":
                raise ValueError("Multiple or ineligible selections")
            step["pick"] = i
        step["options"].append(option)
    return steps


def history(db, prior):
    expected = {k: v["counts"] for k, v in prior["by_seed"].items() if k.startswith("free.")}
    runs = {k: dict(arm="free", rows=[]) for k in expected}
    for item in joined.rows(db, "heritage", "free"):
        key = "free." + str(item["seed"])
        data = json.loads(item["proposal_json"])
        if (
            key not in runs
            or item["method"] != "free"
            or item["id"] != len(runs[key]["rows"])
            or any(
                v != data.get(k) for k, v in item.items() if k not in ("method", "proposal_json")
            )
        ):
            raise ValueError("Wrong parent path or changed proposal")
        if data["status"] == "measured":
            if e.stamp(data["removed"]) != data["carbon_sha256"]:
                raise ValueError("Changed historical body")
            e.units(data)
        runs[key]["rows"].append(data)
    if len(runs) != 3 or any(
        Counter(r["status"] for r in v["rows"]) != expected[k] for k, v in runs.items()
    ):
        raise ValueError("Incomplete prior proposals")
    return runs


def selection(db):
    docs, _ = plans(db)
    prior = docs["paths"]
    searches = {k: proposals(db, k) for k in e.PLANS}
    found = e.nominations(prior, history(db, prior), searches)
    if any(v != docs["trim"][k] for k, v in found.items()):
        raise ValueError("Changed trim or control")
    return found


def bodies(db, policy):
    """Return each winning chain and cumulative mass, including the starting gear."""
    docs, _ = plans(db)
    steps = proposals(db, policy)
    stats, drawings = e.replay(docs["paths"], policy, steps)
    plan = docs["trim"]
    if stats != plan["paths"][policy] or any(plan["nominees"][k] != v for k, v in drawings.items()):
        raise ValueError("Wrong mass milestones")
    row = e.first(docs["paths"])
    yield dict(cuts=0, chain=[], **row)
    for step in steps:
        if step["pick"] is not None:
            move = step["options"][step["pick"]]
            row = e.next_body(row, move)
            yield dict(cuts=step["step"] + 1, chain=move["chain"], **row)


def trials(db):
    docs, pins = plans(db)
    gears = {k: v["mass_mDa"] for k, v in docs["trim"]["nominees"].items()}
    for t in joined.trials(db, "followup", (None,), gears, 21):
        if json.loads(t["record_json"])["plan"] != pins["trim"]:
            raise ValueError("Unexpected measurement plan")
        yield t


def grade(db):
    docs, _ = plans(db)
    op = docs["opposed"]
    raw = {t["gear"]: json.loads(t["record_json"]) for t in trials(db)}
    grades = result.grade(
        docs["trim"], docs["paths"], docs["prior"], raw, op["fields"], op["limits"]
    )
    joined.loads(db, "followup", old.load_rows("paths", docs, raw, grades["all_drawings"]))
    return grades


def points(db, trial, *, stock=None):
    if trial["study"] != "followup" or trial["level"] is not None:
        raise ValueError("Use a Trimmed Gears trial")
    yield from joined.endpoints(db, trial, "paths", stock)
