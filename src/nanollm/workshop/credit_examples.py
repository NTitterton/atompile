"""Join the two public training sets without touching a held-out prompt."""

from __future__ import annotations

import json

import pyarrow as pa

from atompile import repair_set
from atompile.fetch import digest
from nanollm.rival import archive, game

from . import credit, experience, preferences

SUPERVISION = pa.schema(
    dict(
        **archive.ID,
        prompt=pa.string(),
        parent=archive.BUILD,
        installation=archive.STRESS,
        diagnosis=pa.int8(),
        command=pa.string(),
        commanded=archive.BUILD,
        parent_score=pa.float64(),
        score=pa.float64(),
        gain=pa.bool_(),
        random=pa.bool_(),
    )
)
PREFERENCES = pa.schema(
    dict(
        id=pa.string(),
        round=pa.int16(),
        lane=pa.int8(),
        prompt=pa.string(),
        parent=archive.BUILD,
        installation=archive.STRESS,
        diagnosis=pa.int8(),
        parent_score=pa.float64(),
        codes=pa.list_(pa.string()),
        scores=pa.list_(pa.float64()),
        eligible=pa.bool_(),
        winner=pa.int8(),
        loser=pa.int8(),
        chosen=pa.string(),
        rejected=pa.string(),
        chosen_score=pa.float64(),
        rejected_score=pa.float64(),
    )
)


def lessons(decisions, targets, masks):
    good = set(masks["gain"])
    random = set(masks["random"])
    if not (good | random) <= decisions.keys() or decisions.keys() != targets.keys():
        raise ValueError("Mask refers to missing measurements")
    rows = []
    for key, d in sorted(decisions.items()):
        target = targets[key]
        if (
            d["output"] != target["command"]
            or key != d["id"]
            or key != target["id"]
            or (target["score"] > target["parent_score"]) != (key in good)
        ):
            raise ValueError("Unmatched command, identity or gain")
        rows.append(
            dict(
                **{k: d[k] for k in archive.ID},
                prompt=d["input"],
                parent=d["parent"],
                installation=d["installation"],
                diagnosis=d["diagnosis"],
                **{k: target[k] for k in ("command", "commanded", "parent_score", "score")},
                gain=key in good,
                random=key in random,
            )
        )
    return experience.table(SUPERVISION, rows)


def supervise(db):
    d, t = [repair_set.rows(db, k) for k in ("decisions", "targets")]
    path = db.root / "provenance"
    layout = json.loads((path / "layout.json").read_bytes())
    if layout["game"] != game.PIN or digest(path / "rivals.json") != game.PIN:
        raise ValueError("Wrong decision source")
    # This also checks the prompt, commanded geometry and preselected split.
    for _ in repair_set.pairs(d, t, layout, game.settings()):
        pass
    masks = credit.labels(t.values())
    return lessons(d, t, masks), masks


def siblings(decisions, replies, pairs):
    # Keep all four answers and explicitly retain prompts with no eligible pair.
    by_id = {key: {} for key in decisions}
    for row in replies:
        key, i = row["id"], row["candidate"]
        if key not in by_id or i in by_id[key]:
            raise ValueError("Missing or repeated sample")
        by_id[key][i] = row
    eligible = {p["id"]: p for group in pairs["rounds"] for p in group}
    if len(eligible) != pairs["count"]:
        raise ValueError("Multiple preference pairs for the same decision")
    out = []
    for key, d in sorted(decisions.items()):
        group = by_id[key]
        if key != f"league.{d['round']:03}.{d['lane']:02}" or key != d["id"]:
            raise ValueError("Wrong round or lineage")
        tag = eligible.pop(key, None)
        if preferences.pair(list(group.values()), credit.settings()["preference"]["margin"]) != tag:
            raise ValueError("Wrong preference assignment")
        winner, loser = (tag["winner"], tag["loser"]) if tag else (None, None)
        out.append(
            dict(
                **{
                    k: d[k]
                    for k in (
                        "id",
                        "round",
                        "lane",
                        "prompt",
                        "parent",
                        "installation",
                        "diagnosis",
                    )
                },
                parent_score=d["grade"],
                codes=[group[i]["code"] for i in range(1, 5)],
                scores=[group[i]["grade"] for i in range(1, 5)],
                eligible=bool(tag),
                winner=winner,
                loser=loser,
                chosen=group[winner]["code"] if winner else None,
                rejected=group[loser]["code"] if loser else None,
                chosen_score=group[winner]["grade"] if winner else None,
                rejected_score=group[loser]["grade"] if loser else None,
            )
        )
    if eligible:
        raise ValueError("Missing parent of a preference")
    return experience.table(PREFERENCES, out)


def replay(db):
    decisions = repair_set.rows(db, "decisions")
    replies = list(preferences.published(db))
    pairs = preferences.inventory(replies)
    return siblings(decisions, replies, pairs), pairs
