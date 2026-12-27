"""Check the distinction between selection, exploration and reward variation."""

from dataclasses import asdict

import pytest

from nanollm.rival import game, program
from nanollm.workshop import contrast


def fixture():
    start = game.Build(0, 0, 82.35, 0, 0)
    key = "league.000.00"
    parent = dict(
        id=key, round=0, lane=0, parent=asdict(start), choice=0, selected=asdict(start), grade=0.2
    )
    replies = [
        dict(
            id=key,
            candidate=i + 1,
            code=str(program.Edit(i, 0, 0, 0, 0, 0)),
            build=asdict(start),
            grade=0.2,
            advantage=0.0,
            reward=0.22,
            retained=False,
        )
        for i in range(4)
    ]
    return parent, replies


def test_a_changed_diagnosis_does_not_make_a_new_machine():
    parent, replies = fixture()
    d = contrast.decision(parent, replies[::-1])
    assert d["unique"] == 1 and not d["nonzero"]
    s = contrast.summarize([d])
    assert s["distinct_builds"]["1"] == 1 and not s["different_scores"]
    assert s["mean_gain"] == s["best_possible_gain_in_group"] == 0.0


def test_a_promoted_change_can_reduce_delivery():
    parent, replies = fixture()
    move = program.Edit(1, 0, 59, 0, 0, 0)
    child = asdict(move.apply(game.Build(**parent["parent"])))
    parent.update(choice=1, selected=child)
    replies[0].update(
        code=str(move), build=child, grade=0.199, reward=0.23, advantage=0.01, retained=True
    )
    for r in replies[1:]:
        r["advantage"] = -0.01 / 3
    s = contrast.summarize([contrast.decision(parent, replies)])
    assert s["multiple_cuts"] == s["changed"] == s["nonzero_advantage"] == 1
    assert s["below_best"] == s["losses"] == s["promotions"] == 1
    assert not s["improvements"] and not s["spread_at_least_001"]
    assert s["absolute_advantage"] == pytest.approx(0.02)
    assert s["best_possible_gain_in_group"] == 0


def test_require_complete_groups_and_consistent_credits():
    parent, replies = fixture()
    with pytest.raises(ValueError, match="four siblings"):
        contrast.decision(parent, replies[:-1])
    with pytest.raises(ValueError, match="unexpected parent"):
        contrast.analyze([parent], replies)
    replies[1]["advantage"] = -0.01
    with pytest.raises(ValueError, match="centered"):
        contrast.decision(parent, replies)
    replies[2]["grade"] = 0.5
    with pytest.raises(ValueError, match="Identical"):
        contrast.decision(parent, replies)
