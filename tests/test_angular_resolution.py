"""Check angular subsets, cyclic optimization with stops and period constraints."""

from itertools import product

import pytest

from atompile import angular_resolution as q


def test_nesting():
    rows = list(range(q.SIZE))
    for k in q.PER_PITCH:
        points = q.subset(rows, k)
        assert len(points) == 16 * k
        assert points[4] / q.FINE == 4 / k
        assert not set(p * 2 for p in points).intersection(range(1, 8192, 2))
    with pytest.raises(ValueError):
        q.subset(rows[1:], 32)
    with pytest.raises(ValueError):
        q.subset(rows, 48)


def test_order_and_balance():
    rows = [dict(index=i, teeth=[i], ticks=[[0, 1, 2, 3], [0, 1, 2, 3]]) for i in range(16)]
    rows[0]["ticks"][0][0] = "endpoint"
    rows[0]["ticks"][0][1] = 10**8
    rows[0]["ticks"][0][2] = "phase"
    rows.append(dict(index=16, teeth=[0, 15], ticks=[list(range(16)), list(range(16))]))
    factors = q.matrices(rows)
    best = q.resolved(factors, set(), False)
    assert best == q.resolved(factors, set(), True)
    assert best["16"]["word"] == "3" + "0" * 15
    assert best["16"]["misses"] == 0
    assert best["16"]["squared_ticks"] == 18 + 2 * 12**2
    alt = q.resolved(factors, {q.game.read(best["16"]["word"])}, False)
    assert alt["16"]["word"] != best["16"]["word"]
    for k in (1, 2, 4):
        low = min(q.ring.evaluate(factors, seq * (16 // k)) for seq in product(range(4), repeat=k))
        goal = best[str(k)]
        assert low == (goal["misses"], goal["squared_ticks"], q.game.read(goal["word"]))
    assert q.at(rows, "0" * 16)[0][0] == q.cost.MIN + 1
    assert q.at(rows, "3" + "0" * 15)[-1] == [12, 12]
    assert len(q.assignments({str(k): best for k in q.PER_PITCH})) == 15


def test_compact():
    term = dict(index=0, teeth=[7], ticks=[[0, 1, 2, 3], [4, 5, 6, 7]])
    f = q.factor(term, 0)
    acc = q.compress([f] * q.SIZE)
    assert len(acc) == 1 and acc[0].costs[-1] == (0, (9 + 49) * 4096)
    for row in (
        term | dict(index=1),
        term | dict(teeth=[3, 10]),
        term | dict(ticks=[[1, 2], [3, 4]]),
    ):
        with pytest.raises(ValueError):
            q.factor(row, 0)
    with pytest.raises(ValueError):
        q.inventory([term])
