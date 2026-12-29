"""The prompt never exposes solved sectors. Match centered rules and the exact game."""

import copy

import numpy as np
import pytest

from atompile import sectors as s


def example():
    return dict(
        mass_Da=120883,
        score_milli=126462,
        options=[
            [8, 162, 223, -5, 105, 172, -6, 1157, 38469, 37312],
            [2, 189, 275, 17, 226, 188, 1, 1, 110, 109],
            [2, 50, 273, -26, 178, 153, -3, 1, 1, 0],
            [8, 162, 223, -5, 230, 158, 1, 1157, 38676, 37519],
            [8, 162, 223, -5, 136, 173, -6, 1157, 40393, 39236],
            [2, 168, 277, 15, 62, 152, -4, 1, 1, 0],
        ],
    )


def test_order():
    data = example()
    before = s.prompt(data)
    after = s.prompt(data, "relabelled")
    assert "A 8 162 223 -5 105 172 -6 1157 38469 37312" in before
    assert "D 8 162 223 -5 105 172 -6 1157 38469 37312" in after
    assert s.prompt(data) == before
    assert [s.permutation("relabelled")[i] for i in s.permutation("relabelled")] == list(range(6))
    source = dict(
        pair_mDa=120883000,
        spring_A2=126.462,
        options=[dict(features=v, ranked="private") for v in data["options"]],
        label=7,
    )
    assert s.observe(source) == data
    with pytest.raises(ValueError):
        s.prompt(dict(data, label=7))
    with pytest.raises(ValueError):
        s.prompt(data, "other")
    for j, w in ((0, True), (0, 1), (2, 301), (9, 7)):
        bad = copy.deepcopy(data)
        bad["options"][0][j] = w
        with pytest.raises(ValueError):
            s.prompt(bad)


def test_outcomes():
    x = np.ones((7, 16))
    x[1, :] = 1.003
    x[2, 3:] = 1.009
    x[3, 2] = 1.0006
    bits = s.outcomes(x)
    assert s.score(bits) == pytest.approx([1, 5 / 16, 0, 0, 0, 0])
    assert s.matrix(bits)[1, 0] == 0 and s.matrix(bits)[1, 4] == 0.5
    assert s.matrix(bits)[0, 0] == 1.0
    assert s.score(s.outcomes(x, True)).tolist() == [1, 1, 0, 0, 0, 0]
    assert s.score(s.outcomes(x, threshold=500))[2] == 1 / 16
    assert s.score(s.outcomes(x, threshold=5000))[0] == 0
    assert s.changes(x)[1, 7] == pytest.approx(9000.0)
    with pytest.raises(ValueError):
        s.changes(x, 1)
    with pytest.raises(ValueError):
        s.outcomes(x, threshold=1)
    for v in (np.zeros((7, 16)), x[:5], np.full((7, 16), np.nan)):
        with pytest.raises(ValueError):
            s.stiffness(v)
    x[3, 2] = 1.002
    with pytest.raises(ValueError):
        s.outcomes(x)
    with pytest.raises(ValueError):
        s.matrix(np.full((6, 8), 2))


def test_controls():
    obs = example()
    rotated = copy.deepcopy(obs)
    rotated["options"] = obs["options"][3:] + obs["options"][:3]
    b = np.zeros((6, 8), np.uint8)
    b[3] = 1
    r = s.Rules([obs], [b])
    assert r.predict(obs) == dict(first=0, loss=1, gain=4, net=4, ridge=3)
    assert r.predict(rotated)["ridge"] == 0
    assert r.controls([obs, rotated])["gain"] == [4, 1]
    assert np.ptp(s.features(obs), axis=0).max() > 0
    with pytest.raises(ValueError):
        s.Rules([obs], [])
    with pytest.raises(ValueError):
        r.controls([])
