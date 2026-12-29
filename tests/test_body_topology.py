"""Mass, carbon bookkeeping and controls on the H16 thinning experiment."""

import random
from collections import defaultdict

import numpy as np
import pytest

from nanollm.workshop import body_cuts as c
from nanollm.workshop import body_topology as t


def test_shared_scores():
    _, body = c.stock()
    initial, u = t.shares(body)
    assert initial == t.v.screen(body.base)
    assert len(u) == len(body.sites) == 3100 and (u >= 0).all()
    assert 0 < u.sum() < initial["score_A2"]
    grid = next(c.circles())
    ids = body.project(grid)
    before = body.build(ids)
    stats, values = t.shares(body, before)
    assert stats == t.v.screen(before.part)
    assert np.array_equal(body.sites[values < 0], ids)
    assert len(values) == len(u)


def test_tilt():
    x = np.array([[22.0, 0], [-22.0, 0], [22.0, 0], [0.0, 22.0]])
    old = np.array([True, False, False, False])
    rank = np.array([-10.0, 0.0, -0.001, 2.0])
    assert t.balance(x, old, rank, 1).tolist() == [1]
    with pytest.raises(ValueError, match="selection"):
        t.balance(x, old, rank, 4)
    assert t.balance(x, old, rank, 3).tolist() == [1, 2, 3]


def test_preserve_carbon_groups():
    _, body = c.stock()
    u = np.array([], int)
    a = body.sites[:5]
    for old, extra in [
        (a, a),
        (u, np.array([len(body.z)])),
        (u, a.astype(float)),
        (u, np.array([-1])),
        (u, np.flatnonzero(~body.allowed)[:1]),
        (a, u),
    ]:
        with pytest.raises(ValueError):
            t.project(body, old, extra)
    # Projecting the same set in another order makes the same boundary.
    seed = body.project(next(c.circles()))
    q = t.project(body, u, seed[::-1])
    assert np.array_equal(q, seed)
    other = np.setdiff1d(body.sites, seed)[:30]
    more = t.project(body, seed, other)
    assert np.isin(seed, more).all()
    assert np.array_equal(more, t.project(body, seed, other[::-1]))


def test_parent_bands():
    field = np.ones(5)
    base = t.State(-1, 10000, 1.0, field)
    pool = defaultdict(list)
    t.put(pool, base, base)
    for i in range(7):
        t.put(pool, t.State(i, 9850, 0.7 + i * 0.01, field), base)
    assert set(pool) == {0, 1}
    assert [q.id for q in pool[1]] == [6, 5, 4, 3]
    with pytest.raises(ValueError, match="Parent"):
        t.put(pool, t.State(10, 9000, 0.8, field), base)
    rng = random.Random(5)
    control = random.Random(5)
    for i in range(20):
        p, w, a, n = t.parameters(rng, i, pool, base)
        assert p.id in (-1, 3, 4, 5, 6) and w in t.WIDTHS and a in t.AXIAL and n > 0
        if i % 2 == 0:
            assert p.id != -1
        for _ in range(5):
            control.random()
    assert rng.getstate() == control.getstate()


def test_selected_path_and_misses():
    assert t.winner([]) is None
    rows = [
        dict(id=0, result="intermediate", parent=-1, new=[1, 3]),
        dict(
            id=1,
            parent=0,
            new=[4],
            result="eligible",
            carbon_sha256=c.stamp([1, 3, 4]),
            proxy={"score_A2": 3.0},
            pair_mDa=50,
        ),
    ]
    assert t.winner(rows) == rows[1]
    path, ids = t.lineage(rows, 1)
    assert path == [0, 1] and ids.tolist() == [1, 3, 4]
    rows[1]["parent"] = 1
    with pytest.raises(ValueError, match="ancestor"):
        t.lineage(rows, 1)
    rows[1]["parent"] = 0
    rows[0]["new"].append(4)
    with pytest.raises(ValueError, match="Repeated"):
        t.lineage(rows, 1)


def test_invalid_search():
    with pytest.raises(ValueError):
        t.generate("fixed", -1)
    with pytest.raises(ValueError):
        t.generate("unknown", t.SEEDS[0])
    with pytest.raises(ValueError):
        t.generate("updated", t.SEEDS[0], attempts=t.ATTEMPTS + 1)
    with pytest.raises(ValueError):
        t.weights(2.0, 1.0)
    with pytest.raises(ValueError):
        t.recover({}, "fixed", 0)
