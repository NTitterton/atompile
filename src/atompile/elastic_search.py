"""Read and replay the topology searches in AtomPile Elastic Gears.

The solver responses here are predictions of a linear carbon spring model.
Use elastic_gears for the separate AIREBO follow-up on submitted designs.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from . import regrow as m
from . import sector_tables
from .gear_bodies import cuts
from .shim_results import rows


def restored(parent, remove, fill, expected):
    """IDs are deletions relative to tooth-edited H16. Fill restores sites."""
    for group in (parent, remove, fill):
        if (
            not isinstance(group, list)
            or group != sorted(set(group))
            or any(type(i) is not int or not 0 <= i < 11274 for i in group)
        ):
            raise ValueError("Expected sorted H16 carbon indices")
    if set(parent).intersection(remove) or not set(fill).issubset(parent):
        raise ValueError("Illegal transition")
    result = sorted(set(parent).difference(fill).union(remove))
    if cuts.stamp(result) != expected:
        raise ValueError("Changed carbon set")
    return result


def thin(rows):
    """Recover every drawing and eligible parent in one 512-attempt search."""
    history = {}
    ident = None
    for i, q in enumerate(rows):
        key = (q["seed"], q["policy"])
        if ident is None:
            ident = key
            history[-1] = q["parent_carbons"]
        if (
            key != ident
            or q["id"] != i
            or q["parent"] not in history
            or history[q["parent"]] != q["parent_carbons"]
            or len(q["requested"]) != q["target"]
            or q["requested"] != sorted(set(q["requested"]))
        ):
            raise ValueError("Wrong parent or requested deletion")
        ids = restored(q["parent_carbons"], q["new"], [], q["carbon_sha256"])
        if q["result"] == "scored":
            if not q["pair_mDa"] or not q["proxy"] or q["proxy"]["score_A2"] <= 0:
                raise ValueError("Missing spring response")
            history[i] = ids
        elif (
            q["result"] not in ("imbalance", "duplicate", "no change")
            or q["proxy"] is not None
            or q["pair_mDa"] is not None
        ):
            raise ValueError("Changed screening result")
        yield ids
    if len(history) == 0 or i != 511:
        raise ValueError("Expected a full search")


def swapped(entries):
    """Replay the decision to adopt each best equal-composition change."""
    current = score = ident = None
    seen = set()
    for i, q in enumerate(entries):
        if i == 0:
            ident = q["seed"], q["policy"]
            current = q["parent_carbons"]
            score = q["initial_A2"]
            seen.add(cuts.stamp(current))
        if (
            (q["seed"], q["policy"]) != ident
            or q["round"] != i
            or q["parent_carbons"] != current
            or q["before"] != cuts.stamp(current)
            or score != q["initial_A2"]
        ):
            raise ValueError("Unexpected exchange parent")
        choice = None
        best = current
        charged = 0
        for j, e in enumerate(q["attempts"]):
            if charged == 8 or not 2 <= len(e["remove"]) == len(e["fill"]) <= 10:
                raise ValueError("Wrong chain length or excess attempt")
            key = e["carbon_sha256"]
            ids = restored(current, e["remove"], e["fill"], key)
            kind = e["result"]
            if (key in seen) != (kind == "repeat") or kind not in ("repeat", "imbalance", "scored"):
                raise ValueError("Incorrect repeat or outcome")
            seen.add(key)
            val = e["score_A2"]
            if (kind == "scored") != (val is not None):
                raise ValueError("Mismatched score")
            if val is not None:
                charged += 1
                if m.rating(val) > score:
                    best = ids
                    score = val
                    choice = j
        if (
            q["charged"] != charged
            or charged != 8
            or choice != q["chosen"]
            or cuts.stamp(best) != q["after"]
            or q["score_A2"] != score
        ):
            raise ValueError("Changed winner or spring budget")
        current = best
        yield current
    if not current or i != 23:
        raise ValueError("Expected a complete swap path")


def candidate(row, letter=None):
    """Return the underlying deletion set at a Regrow step or after any offered edit."""
    return sector_tables.apply(row, letter)


def responses(queries):
    table = {}
    for row in queries:
        key = row["question"]
        if key in table or key != hashlib.sha256(row["prompt"].encode()).hexdigest():
            raise ValueError("Repeated or changed language question")
        scores = {a["player"]: a["logits"] for a in row["scores"]}
        if len(scores) != len(row["scores"]) or tuple(scores) != m.policies.PLAYERS:
            raise ValueError("Missing, repeated or reordered adapters")
        table[key] = dict(question=key, tokens=row["tokens"], logits=scores)
    return table


def recovered(steps, queries, plan):
    """Recreate the exact question ledger and all trajectories from the flat tables."""
    lookups = responses(queries)
    lineup = {
        (k, p): m.Trajectory(k, p, plan["starts"][k], plan["initial"][k]["spring_A2"])
        for k in m.STARTS
        for p in m.ALL
    }
    ridge = m.Registered(plan["ridge"])
    demand = defaultdict(dict)
    for row in steps:
        k, p = row["start"], row["player"]
        t = lineup[k, p]
        if (
            type(row["turn"]) is not int
            or row["turn"] != len(t.steps) + 1
            or row["body_carbons"] != t.body["body_carbons"]
        ):
            raise ValueError("Different trajectory")
        menu = {a: row[a] for a in ("carbon_sha256", "spring_A2", "available", "options")}
        menu["rejections"] = json.loads(row["rejections_json"])
        if not t.steps and menu != plan["initial"][k]:
            raise ValueError("Incorrect opening menu")
        obs = t.options(menu)
        answer = None
        decision = None
        if obs is not None:
            if p in m.MODELS:
                key = m.question(obs)
                if key not in lookups:
                    raise ValueError("Missing response")
                answer = lookups[key]
                demand[row["turn"]][k, p] = key
            decision = m.decide(p, obs, ridge, answer)
        action = decision or {}
        if row["prompt"] != (m.game.prompt(obs) if obs is not None else None) or any(
            row[name] != action.get(name) for name in ("letters", "tester", "question")
        ):
            raise ValueError("Different input text or decision")
        measured = []
        for value in row["results"]:
            data = {n: v for n, v in value.items() if v is not None}
            measured.append(data)
        t.advance(menu, decision, measured)
        if t.steps[-1]["kept"] != row["kept"] or row["after"] != t.body["carbon_sha256"]:
            raise ValueError("Changed accepted edit")
    seen = set()
    batches = []
    for turn, names in sorted(demand.items()):
        new = []
        for name in lineup:
            if name in names and names[name] not in seen:
                new.append(names[name])
                seen.add(names[name])
        if new:
            batches.append(dict(turn=turn, questions=new))
    if set(lookups) != seen or not all(t.closed for t in lineup.values()):
        raise ValueError("Unused scores or missing steps")
    return dict(
        paths={k + "." + p: t.steps for (k, p), t in lineup.items()},
        queries=lookups,
        batches=batches,
    ), lineup


def steps(db):
    """Compare the reconstructed paths to the initial shapes and the complete history digest."""
    (task,) = rows(db, "rules", "regrow")
    plan = json.loads(task["settings_json"])
    archive, lineup = recovered(
        rows(db, "paths", "practice"), rows(db, "queries", "practice"), plan
    )
    if hashlib.sha256(cuts.encode(archive)).hexdigest() != task["history_sha256"]:
        raise ValueError("Changed repair history")
    return lineup
