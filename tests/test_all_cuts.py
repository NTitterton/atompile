"""A complete ranking costs one physical test per distinct entry up to the budget."""

from __future__ import annotations

import math
from copy import deepcopy
from itertools import combinations
from statistics import mean

import pytest

from atompile import all_cuts as study


@pytest.mark.parametrize(
    "draws", [[0], [8], [0, 8, 8, 2, 5], [7, 7, 7, 7, 0], [0, 0, 1, 1, 3, 4, 7, 8]]
)
def test_exact_reference(draws):
    for k in range(1, len(draws) + 1):
        scores = list(map(max, combinations(draws, k)))
        result = study.uniform(draws, k)
        assert result["draws"] == len(scores)
        assert result["at_least"] == [sum(v >= i for v in scores) for i in range(1, 9)]
        assert result["any_solution"] == scores.count(8)
        assert result["probability"] == scores.count(8) / len(scores)
        assert result["expected_best"] == mean(scores)


@pytest.mark.parametrize(
    "draws,k",
    [([0], 0), ([1], -1), ([3], 2), ([8.0], 1), ([True], 1), ([9], 1), ([], 1), ([8], True)],
)
def test_invalid(draws, k):
    with pytest.raises(ValueError):
        study.uniform(draws, k)


def test_names():
    assert study.name("four", [0, 4, 11, 17]) == "four-00-04-11-17"
    for paths in ([7], [7, 1], [3, 3], [True, 1], [1, 2, 4], [0, 20], [-1, 0], [1, 2.0]):
        with pytest.raises(ValueError):
            study.name("two", paths)
    with pytest.raises(ValueError):
        study.name("other", [1])


def test_rank_and_coverage():
    bank = {
        "second": {"paths": [10], "margin": -3},
        "first": {"paths": [1], "margin": -3},
        "other": {"paths": [7], "margin": 1},
    }
    spring = study.ranking(bank, None)
    assert spring == dict(order=["other", "first", "second"], scores=[1, -3, -3])
    values = [1.0] * 20
    values[10] += 0.001
    model = study.ranking(bank, values)["order"]
    assert model == ["second", "first", "other"]
    scores = {"first": 5, "second": 8, "other": 4}
    read = study.curve(spring["order"], model, scores, [1, 2, 3])
    assert read["first"] == 4 and read["first_complete"] == read["first_best"] == 3
    assert read["budget"]["2"] == dict(best=5, complete=0, different_from_prior=1)
    assert read["budget"]["3"] == dict(best=8, complete=1, different_from_prior=0)
    assert read["changed_vs_prior"] == 2
    for bad in [model[:-1], [*model, model[0]], ["second", "second", "first"]]:
        with pytest.raises(ValueError):
            study.curve(bad, model, scores, [1])
        with pytest.raises(ValueError):
            study.curve(model, bad, scores, [1])
    for budget in (0, 4):
        with pytest.raises(ValueError):
            study.curve(model, model, scores, [budget])
    with pytest.raises(ValueError):
        study.ranking({**bank, "missing": dict(paths=[19], margin=None)}, None)


def test_no_complete_success():
    rank = {k: dict(order=["a", "b", "c"]) for k in study.PLAYERS}
    data = dict(
        a=dict(valid=8, margin_mdeg=-0.004, successes=7),
        b=dict(valid=8, margin_mdeg=0.6, successes=7),
        c=dict(valid=6, margin_mdeg=None, successes=6),
    )
    grade = study.group_result(rank, data)
    assert grade["solved"] == [] and grade["best"] == ["a", "b"]
    assert grade["closest"] == ["b"] and grade["resolved"] == 2
    assert grade["players"]["league"]["first_complete"] is None
    assert grade["uniform"]["2"]["probability"] == 0
    for bad in (dict(valid=5), dict(margin_mdeg=None), dict(margin_mdeg=math.inf), dict(valid=9)):
        changed = deepcopy(data)
        changed["b"].update(bad)
        with pytest.raises(ValueError):
            study.group_result(rank, changed)
    unknown = {k: dict(valid=0, successes=0, margin_mdeg=None) for k in data}
    empty = study.group_result(rank, unknown)
    assert empty["max_margin_mdeg"] is None and empty["closest"] == []
    assert empty["histogram"] == [3] + [0] * 8
