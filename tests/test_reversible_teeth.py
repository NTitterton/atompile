"""Compare every candidate to exact enumeration in small rings with fixed tails."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from atompile import reversible_teeth as api


def sample():
    rows = [
        dict(
            index=i,
            teeth=[i],
            ticks=[[6, 2, 1, 5], [5, 7, 12, 9]] if i < 5 else [[1, 1000, 2000, 3000]] * 2,
        )
        for i in range(16)
    ]
    rows.append(
        dict(index=16, teeth=[0, 1, 15], ticks=[list(range(64)), [i // 30 for i in range(64)]])
    )
    rows.append(dict(index=17, teeth=[3, 4], ticks=[[0] * 16, list(range(16))]))
    return rows


def test_complete_pool():
    rows = sample()
    blocked = {4**12, 4**14}
    # The only possible competitors have the eleven expensive trailing teeth at zero.
    truth = []
    for code in product(range(4), repeat=5):
        key = api.q.ring.code(code + (0,) * 11)
        p, n = zip(*api.q.at(rows, api.q.game.name(key)), strict=True)
        a, b = sum(x * x for x in p), sum(y * y for y in n)
        if key == 0:
            limit = a + b
        if a + b <= limit:
            truth.append([key, a, b, key not in blocked])
    assert len(truth) > 3
    for start in [0, 5, 15]:
        records, out = api.search(rows, blocked, start)
        assert records == truth
        assert out["blocked"] == sum(not r[-1] for r in truth)
        for label, (left, right) in api.MIXES.items():

            def key(row, mixes=(left, right)):
                c, a, b, _ = row
                _, x, y, _ = truth[0]
                return (
                    max(Fraction(a * p + b * (100 - p), x * p + y * (100 - p)) for p in mixes),
                    a + b,
                    c,
                )

            winner = min([r for r in truth if r[-1]], key=key)
            assert out["leaders"][label]["winner"] == api.q.game.name(winner[0])


def test_ties_and_unsupported_points():
    rows = [
        [0, 50, 50, True],
        [1, 40, 60, True],
        [2, 47, 47, True],
        [3, 35, 56, True],
        [4, 49, 45, True],
        [5, 12, 13, False],
    ]
    d = api.decision(rows)
    assert d["tied"] == 2 and d["blocked"] == 1
    assert d["leaders"]["equal"]["winner"] == api.q.game.name(3)
    assert d["leaders"]["any"]["winner"] == api.q.game.name(2)
    assert d["leaders"]["balanced"]["winner"] == api.q.game.name(2)
    assert d["leaders"]["any"]["improved"] == 2
    assert d["signs"] == {"++": 2, "+-": 2, "-+": 0, "--": 0, "ties": 0}
    only = api.decision(rows[:2])["leaders"]["any"]
    assert only["winner"] == api.REFERENCE and not only["challenger"]["improves"]
    b = 2**57
    assert api.ratio([b + 1, b - 1], [b, b], 60) > 1


def test_boundaries_and_guards(monkeypatch):
    for bad in (
        [[0, 1, 2, True]],
        [[0, 0, 1, True], [1, 1, 0, True]],
        [[1, 2, 3, True]],
        [[0, 2, 3, True], [1, 3, 4, True]],
        [[0, 2, 3, True], [0, 1, 2, True]],
        [[0, 2, 3, True], [1, 1, 1, 1]],
    ):
        with pytest.raises(ValueError):
            api.decision(bad)
    with pytest.raises(ValueError):
        api.ratio([0, 1], [1, 1], 101)
    rows = sample()
    rows[0]["ticks"][0][0] = "no seat"
    with pytest.raises(ValueError):
        api.signed(rows)
    terms, _ = api.signed(sample())
    assert api.pairs(terms, 1, 0).size == 0
    with pytest.raises(ValueError):
        api.pairs(terms, 1, np.int64(3))
    monkeypatch.setattr(api, "CAP", 1)
    with pytest.raises(ValueError):
        api.pairs(terms, 1, 1000)
