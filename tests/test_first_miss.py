"""Historical controls and order selection. No force results from the 196 fresh wheels."""

from itertools import permutations

import pytest

from atompile import first_miss as m
from atompile.fetch import digest


def test_optimal_history_exact_against_40320_permutations():
    y = [
        [int(c) for c in s]
        for s in (
            "11111111",
            "01110111",
            "01111100",
            "11101111",
            "11100101",
            "11010101",
            "11110010",
        )
    ]

    def cost(q):
        return sum(next((j for j, i in enumerate(q, 1) if not row[i]), 8) for row in y)

    best = min((cost(q), list(q)) for q in permutations(m.ALL))
    assert m.fit(y) == dict(rows=len(y), tests=best[0], order=best[1])
    assert m.fit([[1] * 8]) == dict(rows=1, tests=8, order=list(m.ALL))
    assert m.fit([[0] * 8]) == dict(rows=1, tests=1, order=list(m.ALL))


@pytest.mark.parametrize(
    "x",
    [[], [0] * 8, [True, *range(1, 8)], [0.0, *range(1, 8)], [-1, *range(1, 8)], list(range(9))],
)
def test_bad_permutation(x):
    with pytest.raises(ValueError):
        m.order(x)


@pytest.mark.parametrize("x", [[], [[0, 0]], [[2] * 8], [[0.0] * 8], [[True] * 8]])
def test_bad_history(x):
    with pytest.raises(ValueError):
        m.fit(x)


def test_symmetric_margins_and_ties():
    q = {"inputs": {"estimate_udeg": [30000, 20000, 21000, 40000, 39000, 48000, 12000, 50000]}}
    assert m.margin(q) == [7, 5, 6, 1, 3, 2, 4, 0]
    assert m.by_rank(q, [0, 2, 3, 4, 5, 6, 7, 1]) == [7, 6, 1, 3, 2, 4, 0, 5]
    assert m.ranked([0.125] * 8, True) == list(m.ALL)
    assert m.ranked([0.5] * 2 + [0.0] * 6, False) == [*range(2, 8), 0, 1]
    assert m.ranked([0.5] * 2 + [0.0] * 6, True) == list(m.ALL)
    with pytest.raises(ValueError):
        m.ranked([0.3] * 8, True)
    with pytest.raises(ValueError):
        m.ranked([float("nan")] * 8, False)
    with pytest.raises(ValueError):
        m.ranked([True] * 8, True)
    q["inputs"]["estimate_udeg"][0] = 0
    with pytest.raises(ValueError):
        m.margin(q)


def test_known_panel_and_precommitment(monkeypatch):
    def forbidden(*args):
        pytest.fail("New load result would leak into schedule")

    allowed = set(m.p.SOURCES) | {"all-cuts-ranks", "four-cuts-list"}
    read = m.p.read
    monkeypatch.setattr(m.p, "read", lambda name: read(name) if name in allowed else forbidden())
    board, plan = m.primary()
    assert len(plan["orders"]) == 35
    assert len({tuple(v) for v in plan["orders"]["margin"]}) == 11
    assert plan["comparisons"]["league"] == dict(distinct=27, different=100, different_first=3)
    assert plan["history"]["history-ranks"]["tests"] == 341
    if m.ORDERS.exists():
        assert m.locked(digest(m.ORDERS))[1] == plan
    with pytest.raises(ValueError):
        m.locked("0" * 64)
    with pytest.raises(ValueError):
        m.learn(board["training"][:-1])
    pred = m.checked(m.p.PRED, plan["inputs"][str(m.p.PRED)])["decisions"]
    board["evaluation"][0]["targets"] = [1] * 8
    with pytest.raises(ValueError):
        m.schedules(board["evaluation"], pred, plan["history"])
    del board["evaluation"][0]["targets"]
    pred["names"].reverse()
    with pytest.raises(ValueError):
        m.schedules(board["evaluation"], pred, plan["history"])
