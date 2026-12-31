"""Inspect the public selection from the original carbon inventory."""

from copy import deepcopy

import pytest

from scripts.workshop import four_cuts as run


def test_initial_paths():
    a = run.study
    a.metadata()
    parent, features = a.start()
    assert parent["mass_mDa"] == 122294479
    assert len(features["chains"]) == 20
    assert set(map(lambda x: len(x[1]), features["chains"])) == {3, 4, 5, 6, 7, 8}
    assert sum(map(len, a.options(features).values())) == 453
    assert len(features["labels"]) == len(a.rule.panel(features["chains"]).labels)


def test_check_all_spring_rows():
    a = run.study
    if not a.PLAN.is_file():
        pytest.skip("Awaiting both spring traversals")
    doc = a.frozen(run.digest(a.PLAN))
    for k, rows in doc["drawings"].items():
        assert len(rows) == a.rule.GROUPS[k][3]
        assert a.rule.winner(rows) == a.rule.winner(rows[::-1])
    for issue in ("missing", "misordered", "cost", "summary", "spring"):
        altered = deepcopy(doc)
        rows = altered["drawings"]["four"]
        if issue == "missing":
            rows.pop()
        if issue == "misordered":
            rows.reverse()
        if issue == "cost":
            altered["features"]["loss_ppm"][0] += 3
        if issue == "summary":
            altered["summary"]["four"]["total"] -= 1
        if issue == "spring":
            first = next(v for v in rows if v["status"] == "eligible" and v["margin"] is not None)
            first["margin"] += 1
        with pytest.raises(ValueError):
            a.inspect(altered)
