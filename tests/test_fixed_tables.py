"""Check score scaling, load order, stops and the two angle grids."""

from pathlib import Path

import numpy as np
import pytest

from atompile import fixed_tables as api


def test_roster_and_splits():
    assert len(api.WORDS) == len(set(api.WORDS)) == 32
    assert [api.word(i) for i in (0, 18, 31)] == ["0" * 16, "0000000000030003", "3000000000033303"]
    with pytest.raises(ValueError):
        api.word(True)
    with pytest.raises(ValueError):
        api.installation("pilot", 0)
    with pytest.raises(ValueError):
        api.turn64("train", 256)
    assert not set(api.LOADS["test"]).intersection(api.LOADS["train"])
    assert sum(api.COUNTS["panels"][p] * len(api.LOADS[p]) for p in api.ANGLES) == 60_325_888
    assert not {api.installation("train", i) for i in range(64)}.intersection(
        api.installation("test", i) for i in range(64)
    )
    assert [api.turn64("train", j) for j in range(256)] == list(range(0, 1024, 4))
    assert [api.turn64("test", j) for j in range(512)] == list(range(1, 1024, 2))
    with pytest.raises(ValueError):
        api.evidence(Path("no-manifest"), sha256="bad")


@pytest.mark.parametrize("part", ["train", "test"])
def test_stops_and_planes(part):
    c = api.c
    n = api.ANGLES[part]
    values = np.zeros((n, len(api.LOADS[part])), dtype="<i4")
    values[:4, 0] = [c.MIN, c.CLIP + 1, -c.CLIP, 3]
    result = api.losses(values, part)
    assert result["cost"][0] == c.MISS**2 + 2 * c.CLIP**2 + 9
    assert result["missed"][0] == result["clipped"][0] == 1
    assert np.array_equal(c.square(values).sum(0), result["cost"])
    api.validated(result, part)
    result["cost"][0] = c.MISS**2
    with pytest.raises(ValueError):
        api.validated(result, part)
    values[0, 0] = c.MIN + len(api.g.STOPS)
    with pytest.raises(ValueError):
        api.losses(values, part)
    with pytest.raises(ValueError):
        api.losses(values[::2], part)


def test_one_choice_across_all_settings():
    costs = np.zeros((32, 64, 36), dtype=np.int64)
    scale = 512 * 1000**2
    costs[:, 11, 8] = np.arange(32) * scale
    costs[0, 3, 0] = 20 * scale
    game = api.Surface("test", costs)
    assert game.worst(0) == dict(word=api.word(0), site=3, torque=719, cost=20)
    assert game.worst(31) == dict(word=api.word(31), site=11, torque=819, cost=31)
    best = game.moves(0, 1)
    assert len(best) == 5
    assert best[0] == dict(word=api.word(1), mask=1, teeth=[0], change=-19)
    double = game.moves(31, 2)
    assert len(double) == 10
    assert double[0] == dict(word=api.word(7), mask=7, teeth=[13, 15], change=-24)
    assert game.interactions()["measured"] == 11 * scale
    with pytest.raises(ValueError):
        game.moves(0, 3)
    with pytest.raises(ValueError):
        game.worst(-1)
    with pytest.raises(ValueError):
        api.Surface("train", costs)
    with pytest.raises(ValueError):
        costs[3, 2, 1] = 1


def test_cost_stream_order(monkeypatch):
    values = dict(cost=[0] * 38, missed=[0] * 38, clipped=[0] * 38)
    index = [dict(site=3, words=[api.word(2)])]
    monkeypatch.setattr(api, "sites", lambda *_: index)
    for bad in [
        [],
        [dict(site=2, word=api.word(2), **values)],
        [dict(site=3, word=api.word(1), **values)],
    ]:
        monkeypatch.setattr(api.archive, "rows", lambda *_, data=bad: iter(data))
        with pytest.raises(ValueError):
            api.outcomes(None, "train")
    monkeypatch.setattr(
        api.archive, "rows", lambda *_: iter([dict(site=3, word=api.word(2), **values)])
    )
    assert api.outcomes(None, "train") == [{api.word(2): values}]
