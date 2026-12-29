"""Test the midpoint comparison and its separation from selection angles."""

import numpy as np
import pytest

from atompile import angle_results as r

q = r.q


def test_ledger():
    controls = {
        k: {"word": "0" * 16, "misses": 0, "squared_ticks": 0} for k in map(str, q.ring.PERIODS)
    }
    options = {str(k): dict(controls) for k in q.PER_PITCH}
    options["256"]["16"] = {"word": "3" * 16, "misses": 0, "squared_ticks": 0}
    picks = dict(search=options, roles=q.assignments(options))
    lib = [dict(index=i, teeth=[], ticks=[[0], [0]]) for i in range(q.SIZE)]
    direct = {}
    for word in set(picks["roles"].values()):
        values = np.zeros((8192, 6), dtype=np.int64)
        values[1::2, :2] = 1000 if word == "3" * 16 else 2000
        values[1::2, 2:] = 500 if word == "0" * 16 else 1000
        direct[word] = dict(interpolated=values[::2, :2], refined=values, residual=0)
    older = {w: v["refined"][::8, :2] for w, v in direct.items() if w in q.game.NOMINAL.values()}
    note = r.analysis(picks, lib, direct, older)
    assert note["primary"]["rms_percent"] == -50
    assert note["primary"]["lower_cost"] == "indexed"
    assert note["pairs"]["256"]["odd"]["paired"]["750"]["rms_percent"] == 100
    assert note["pairs"]["256"]["even"]["paired"]["925"]["lower_cost"] == "tied"
    assert note["pairs"]["128"]["different"] == 0
    assert note["prior_count"] == 4096 and note["checked"] == 8192 * 3
    direct["0" * 16]["refined"][0, 0] = 2
    with pytest.raises(ValueError, match="local torque"):
        r.analysis(picks, lib, direct, older)


def test_misses():
    a = r.summary(np.array([q.cost.MIN, 100, 200]))
    b = r.summary(np.array([q.cost.MIN + 1, 0, 0]))
    c = r.summary(np.array([0, 0, 1000]))
    assert a["stops"]["no seat"] == 1
    assert r.change(a, b)["rms_percent"] is None
    assert r.change(a, b)["lower_cost"] == "uniform"
    assert r.change(c, a)["lower_cost"] == "indexed"
    assert r.change(c, a)["squared_ticks_change"] is None
    empty = r.summary(np.array([q.cost.MIN] * 3))
    assert r.change(empty, empty)["lower_cost"] is None
    assert r.summary(np.array([10**9] * 100))["squared_ticks"] == 10**20


def test_invalid_cases():
    with pytest.raises(ValueError):
        r.checked([[q.cost.MIN + 7]], 1, 1)
    with pytest.raises(ValueError):
        r.checked([[1.2]], 1, 1)
    with pytest.raises(ValueError):
        r.change(r.summary(np.array([1])), r.summary(np.array([1, 2])))
