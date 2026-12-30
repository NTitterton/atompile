"""Two equal presentations of legal paired edits with a shared physical tie rule."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import two_orders as q


def test_average_can_find_a_third_legal_pair():
    row = dict(chains=list("ABCD"), pairs=[[0, 1], [0, 2], [0, 3]])
    forward = [1, 3, 2, 0]
    second = [1, 0, 2, 3]
    chosen = q.pair(row, forward, second[::-1])
    assert chosen == dict(
        original=0, reverse=2, combined=1, kind="third", tied=False, one_endpoint=True
    )
    inverse = q.pair(row, second, forward[::-1])
    assert inverse["combined"] == 1
    assert q.pair(row, forward, forward[::-1])["kind"] == "agree"
    assert q.combine([0, 2], [4, 2]) == (0, 2)
    for bad in ([0.0], [1, np.inf], [[1, 2]]):
        with pytest.raises(ValueError):
            q.combine([2, 1], bad)


def test_coin_baseline():
    raw = np.repeat(np.array([q.t.FAILED, 0, 2000])[:, None], 8, axis=1)
    data = q.prior.measurements(raw)
    read, change = q.compare([data], [2], [0], [1])
    assert change[0, 0] == 1 and change[0, 1] == 1 and change[0, 5] == -0.5
    assert read[0, 0, 0] == 0.5
    for bad in (-1, True, 3):
        with pytest.raises(ValueError):
            q.compare([data], [bad], [0], [1])


def test_each_drawing_and_seed_counts():
    cases = [
        (dict(id=k, branch=b, seed=345), dict(id=k, pairs=[[1, 2], [1, 3], [1, 4]]))
        for k, b in zip(("a", "b"), q.prior.ARMS, strict=True)
    ]
    note = {v: dict(designers={k: [j, j] for k in q.t.DESIGNERS}) for j, v in enumerate(q.t.VIEWS)}
    choices = dict(
        ids=["a", "b"],
        decisions={k: dict(moves=[2, 1], cases=["third", "reverse"]) for k in q.t.DESIGNERS},
    )
    panels = np.repeat(np.array([-2000, 0, 2000])[:, None], 16, axis=1)
    test = q.grade(cases, [panels, panels], note, choices)
    assert test["primary"]["n"] == 2
    assert test["primary"]["score"] == 0.5
    detail = test["grids"]["original"]["league"]
    assert detail["cases"]["third"]["n"] == 3
    assert detail["cases"]["third"]["score"] == 0.75
    assert detail["groups"]["updated.345"]["score"] == 0.25
    assert detail["combined"]["pass_all"] == 0.5


def test_saved_choices():
    path = Path("reports/two-orders-choices.json")
    if not path.is_file():
        pytest.skip("Need the combined decisions")
    data = json.loads(path.read_bytes())
    baseline = json.loads(Path("reports/exchange-choices.json").read_bytes())
    assert data["ids"] == baseline["ids"]
    for k, group in data["decisions"].items():
        assert group["counts"]["agree"] == baseline["diagnostics"]["same"][k]
        assert len(group["moves"]) == sum(group["counts"].values()) == 440


def test_differences():
    path = Path("reports/two-orders.json")
    if not path.is_file():
        pytest.skip("Need the complete original comparison")
    result = json.loads(path.read_bytes())
    for policies in result["grids"].values():
        for k, entry in policies.items():
            delta = entry["delta"]
            assert delta["n"] == delta["better"] + delta["same"] + delta["worse"] == 440
            assert sum(v["n"] for v in entry["cases"].values()) == 440 * (1 if k == "base" else 3)
            for metric in q.prior.METRICS:
                assert entry["single"][metric] == pytest.approx(
                    (entry["original"][metric] + entry["reverse"][metric]) / 2
                )
                assert delta[metric] == pytest.approx(
                    entry["combined"][metric] - entry["single"][metric]
                )
