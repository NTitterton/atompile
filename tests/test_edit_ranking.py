"""Show that option order cannot select a different physical chain pair."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import edit_ranking as k
from nanollm.workshop import regrow as r


@pytest.fixture
def obs():
    s = r.read(r.ROOT)
    key = r.m.STARTS[0]
    return k.game.observe({**s["starts"][key], **s["initial"][key]})


def changed(obs, order):
    return dict(obs, options=[obs["options"][int(i)] for i in order])


def test_every_order(obs):
    assert k.invariance(obs) == 720
    assert len(set(map(tuple, k.PERMUTATIONS.tolist()))) == 720
    expected = {v: k.questions(obs, v) for v in k.VIEWS}
    for order in k.PERMUTATIONS:
        view = changed(obs, order)
        assert all(expected[v] == k.questions(view, v) for v in k.VIEWS)
        for scores in ([4, 0, 2, 1, 9, 6], [4, 4, 4, 4, 4, 4]):
            raw, ix = k.physical(obs, scores)
            new, j = k.physical(view, scores)
            assert order[j] == ix
            np.testing.assert_array_equal(new, raw[order])


def test_counts_strict(obs):
    x = deepcopy(obs)
    for row in x["options"]:
        row[-3:] = [10, 15, 5]
    x["options"][0][-3:] = [20, 18, -2]
    x["options"][3][-3:] = [0, 15, 15]
    assert k.counts(x).tolist() == [[0, 5], [1, 1], [1, 1], [1, 0], [1, 1], [1, 1]]
    v = k.features(x)
    assert v.shape == (6, 34)
    np.testing.assert_array_equal(v[0, -8:], [0, 5, 0, 25, 1, 0, 0, 0])
    assert "greater gain 1, greater net 0." in k.prompt(x, 3, "ranked")


def test_plain_does_not_read_others(obs):
    x = deepcopy(obs)
    x["options"][0][-3:] = [2, 3, 1]
    assert k.prompt(x, 1, "plain") == k.prompt(obs, 1, "plain")
    assert k.prompt(x, 1, "ranked") != k.prompt(obs, 1, "ranked")
    assert "Others" not in k.prompt(x, 0, "plain")
    assert all(len(s.splitlines()) == 5 for s in k.questions(obs, "plain"))


def test_reject_ambiguity(obs):
    repeated = changed(obs, [0, 0, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="Identical"):
        k.ordering(repeated)
    with pytest.raises(ValueError):
        k.questions(obs, "unseen")
    with pytest.raises(ValueError):
        k.prompt(obs, True, "plain")
    for bad in ([1, 2], [1] * 5 + [float("nan")]):
        with pytest.raises(ValueError):
            k.physical(obs, bad)


def test_ordinal_control(obs):
    bits = np.zeros((1, 6, 8), np.uint8)
    bits[0, 2, :] = 1
    a = k.Ordinal([obs], bits)
    assert a.predict(obs) == 2
    order = [3, 1, 4, 0, 5, 2]
    assert a.predict(changed(obs, order)) == 5
    with pytest.raises(ValueError):
        k.Ordinal([obs], [])
