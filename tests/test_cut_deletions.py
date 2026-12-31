"""Recompute simultaneous nominations with all adaptation seeds."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import cut_deletions as select


def cases():
    paths = [[-1, [2 * j, 2 * j + 1], 0, 177, 0, 300] for j in range(20)]
    paths[-1][3] += 4
    labels = select.trial.panel(paths).labels
    assert len(labels) == 2
    features = dict(chains=paths, loss_ppm=[300.1] * 20, labels=list(labels))
    return features, {k: [[1.0, 2.0], [3.0, 4.0]] for k in select.READS}


def test_precise_endpoints():
    ft, rows = cases()
    name = "bounded-league-" + str(select.roles.SEEDS[0])
    rows[name][0][0] += 4
    scores, arms = select.combine(ft, rows)
    assert scores["base"].tolist() == [-1] * 20
    assert scores["unrounded"].tolist() == [-300.1] * 20
    assert np.max(np.abs(scores["supervised"] - scores["prior"])) < 1e-15
    assert arms[name][0] - scores["prior"][0] == pytest.approx(0.25 * np.tanh(1))
    assert scores["league"][0] - scores["prior"][0] == pytest.approx(0.25 * np.tanh(1) / 3)
    assert scores["league"][19] == pytest.approx(scores["prior"][19])
    assert len(arms) == 9


def test_reject_missing_or_rounded():
    ft, rows = cases()
    for key in ("missing", "reordered", "number", "precision", "bad"):
        item, raw = deepcopy(ft), deepcopy(rows)
        if key == "missing":
            del raw[select.READS[-1]]
        if key == "reordered":
            item["labels"].reverse()
        if key == "number":
            raw["base"][0][0] = True
        if key == "precision":
            raw["base"][1][0] = 1.25 + 1e-11
        if key == "bad":
            raw["base"][0][0] = float("nan")
        with pytest.raises(ValueError):
            select.combine(item, raw)


def test_unique_nominations():
    ft, raw = cases()
    panels = {
        k: [dict(status="eligible", paths=list(range(n[0])), carbon_sha256=k, margin=1)]
        for k, n in select.trial.GROUPS.items()
    }
    plan = dict(features=ft, drawings=panels)
    choices = select.decisions(plan, raw)["predictions"]
    jobs = select.nominated(plan, choices)
    assert len(jobs) == 4
    assert jobs["four-00-01-02-03"]["players"] == sorted(select.trial.PLAYERS)
    old = choices["three"]["supervised"]
    choices["three"]["supervised"] = None
    with pytest.raises(ValueError):
        select.nominated(plan, choices)
    choices["three"]["supervised"] = {**old, "paths": [0, 1, 4]}
    with pytest.raises(ValueError):
        select.nominated(plan, choices)


def test_released_player_replay():
    from scripts.workshop import cut_deletions as run

    if not run.study.VOTES.is_file():
        pytest.skip("Awaiting GPT-OSS scores")
    inventory, doc = run.model.locked(run.digest(run.study.VOTES))
    pred = doc["predictions"]
    assert doc["traversals"] == 2 and doc["batch"] == 1
    assert len(doc["raw"]["logits"]) == 10
    assert len(doc["jobs"]) == len(
        {v["carbon_sha256"] for m in pred.values() for v in m.values() if v}
    )
    rev = deepcopy(inventory)
    for rows in rev["drawings"].values():
        rows.reverse()
    assert select.decisions(rev, doc["raw"]["logits"])["predictions"] == pred
