"""Bound the restored-path test matrix and keep missed signs in the score."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import restore_loads as s


def trial():
    names = [s.players.name([0, 1, 2, 3, 4, i]) for i in range(32)]
    players = {}
    for name in s.players.PLAYERS:
        order = names[:]
        if name == "springs":
            order[0], order[3] = order[3], order[0]
        item = dict(first=order[0], shortlist=order)
        if name in ("league", "prior", "springs"):
            item["four"] = order[:4]
        if name in ("league", "prior", "unrounded"):
            item.update(refined=order[3], rank=4)
        players[name] = item
    jobs = {
        k: dict(paths=[0, 1, 2, 3, 4, j], carbon_sha256=s.r.stamp(k))
        for j, k in enumerate(names[:4])
    }
    drawings = {k: dict(**v, mass_mDa=s.r.MASS) for k, v in jobs.items()}
    results = {}
    template = json.loads(Path("reports/four-cuts.json").read_bytes())["results"][
        "four-09-10-15-19"
    ]
    for k in jobs:
        row = deepcopy(template)
        if k == names[3]:
            for v in row["directions"].values():
                v.update(passed=True, valid=True, returns=True)
            row.update(successes=8, returned=8, valid=8, passed=True)
        results[k] = row
    return dict(players=players, jobs=jobs), drawings, results


def test_first_and_backup_have_separate_scores():
    plan, drawings, results = trial()
    d = s.grade(plan, drawings, results)
    assert not d["primary"] and d["distinct"] == 4 and d["directions"] == 32
    assert d["successes"] == 26 and d["returned"] == 32
    assert len(d["qualifying"]) == 1 and d["one"]["league"]["successes"] == 6
    assert d["refined"]["league"]["passed"] and d["refined"]["league"]["rank"] == 4
    assert d["budgets"]["springs"]["1"]["first"] == 1
    assert d["budgets"]["league"]["1"]["first"] is None
    assert d["budgets"]["league"]["4"]["first"] == 4
    assert d["overlap"]["league/springs"] == {"1": 0, "4": 4, "32": 32}
    accepted = d["qualifying"][0]
    assert d["by_design"][accepted]["first"] == ["springs"]
    assert d["by_design"][accepted]["ranks"] == {"league": 4, "prior": 4, "springs": 1}


@pytest.mark.parametrize(
    "issue",
    [
        "rank",
        "missing",
        "extra",
        "order",
        "hash",
        "mass",
        "changed",
        "missing-policy",
        "repeated",
        "invalid",
        "add-refine",
        "add-four",
        "angle",
        "foreign",
    ],
)
def test_do_not_accept_an_unregistered_change(issue):
    plan, drawings, results = trial()
    d = plan["players"]
    key = d["league"]["first"]
    if issue == "rank":
        d["league"]["rank"] = 33
    elif issue == "missing":
        del results[key]
    elif issue == "extra":
        plan["jobs"]["fake"] = {}
    elif issue == "order":
        d["springs"]["four"].reverse()
    elif issue == "hash":
        drawings[key]["carbon_sha256"] = "x" * 64
    elif issue == "mass":
        drawings[key]["mass_mDa"] += 1
    elif issue == "changed":
        results[key]["valid"] -= 1
    elif issue == "missing-policy":
        del d["league"]
    elif issue == "repeated":
        d["prior"]["shortlist"][-1] = key
    elif issue == "invalid":
        results[key]["valid"] -= 1
        results[key]["directions"]["04+"]["valid"] = False
    elif issue == "add-refine":
        d["base"]["refined"] = key
    elif issue == "add-four":
        d["base"]["four"] = [key]
    elif issue == "angle":
        results[key]["directions"]["04+"]["passed"] = False
    else:
        drawings[key]["paths"] = drawings[d["springs"]["first"]]["paths"]
    with pytest.raises(ValueError):
        s.grade(plan, drawings, results)


@pytest.mark.skipif(
    not Path("reports/restored-paths.json").exists(), reason="Awaiting selected loads"
)
def test_published():
    data = json.loads(Path("reports/restored-paths.json").read_bytes())
    ballot = s.players.locked(data["choices"])
    assert s.grade(ballot, data["drawings"], data["results"]) == data["decision"]
    assert data["states"] == data["repeated"]
