import numpy as np
import pytest

from atompile import eight_signs as d
from atompile import sign_models as s


def test_fit_stationary_and_order_independent():
    train = d.build()["training"]
    coef, rate = s.fit(train)
    _, x = s.readouts(train)
    y = np.array([q["targets"] for q in train]).ravel()
    assert x.shape == (704, 22)
    assert rate == 491 / 704
    grad = x.T @ (s.bernoulli(x @ coef) - y)
    grad[1:] += coef[1:]
    assert abs(grad).max() < 1e-8
    assert s.loss(x, y, coef) < s.loss(x, y, np.zeros_like(coef))
    reverse, prior = s.fit(train[::-1])
    assert prior == rate
    np.testing.assert_allclose(reverse, coef, rtol=0, atol=1e-8)


def test_features_and_clipping():
    src = dict(
        mass_mDa=132_000_000,
        nominal_pN_nm=1265,
        estimate_udeg=[16000, 20000, 27000, 34567, 36543, 40000, 40001, 60000],
    )
    m, x = s.readouts([dict(inputs=src)])
    np.testing.assert_allclose(m[0], [-4, 0, 6, 5.433, 3.457, 0, -0.001, -6])
    np.testing.assert_array_equal(x[:, 0], np.ones(8))
    np.testing.assert_allclose(x[:, 1], m[0])
    np.testing.assert_allclose(x[:, 2], m.mean())
    np.testing.assert_allclose(x[:, 3], m.min())
    np.testing.assert_array_equal(x[:, 4:6], np.ones((8, 2)))
    np.testing.assert_array_equal(x[:, 6:14], np.eye(8))
    np.testing.assert_allclose(x[:, 14:], np.diag(m[0]))
    result = s.predict([dict(inputs=src)], np.zeros(22), 0.625)
    assert result["in-band"].tolist() == [[0, 1, 1, 1, 1, 1, 0, 0]]
    assert np.all(result["logistic"] == 0.5)
    assert np.all(result["majority-frequency"] == 0.625)
    np.testing.assert_allclose(result["soft-band"], 1 / (1 + np.exp(-m)))


def test_view_alignment():
    train = d.build()["training"]
    m, _ = s.readouts(train)
    z = s.views(train)
    assert z.shape == (352, 8)
    np.testing.assert_array_equal(z[37], np.roll(m[9], -2))
    expected = np.repeat(m[:, None, :], 4, axis=1)
    np.testing.assert_array_equal(s.physical(z), expected)
    pair = np.stack((z, z * 2), axis=-1)
    np.testing.assert_array_equal(s.physical(pair), np.stack((expected, expected * 2), axis=-1))
    with pytest.raises(ValueError):
        s.physical(z[:-1])
    z[0, 3] = np.nan
    with pytest.raises(ValueError):
        s.physical(z)


def test_new_drawings_unlabeled():
    data = d.build()
    cases = data["evaluation"]
    controls = s.predict(cases, *s.fit(data["training"]))
    assert all(
        row.shape == (196, 8) and np.isfinite(row).all() and ((row >= 0) & (row <= 1)).all()
        for row in controls.values()
    )
    assert not np.equal(controls["in-band"], 1).all(axis=1).any()
    for item in cases:
        item["targets"] = [1] * 8
    for k, v in s.predict(cases, *s.fit(data["training"])).items():
        np.testing.assert_array_equal(v, controls[k])


def test_reject_bad_inputs():
    train = d.build()["training"]
    with pytest.raises(ValueError):
        s.fit(train[:-1])
    with pytest.raises(ValueError):
        s.solve(np.ones((704, 22)), np.zeros(704))
    train[0]["targets"][0] = 2
    with pytest.raises(ValueError):
        s.fit(train)
    train[0]["inputs"]["answer"] = 1
    with pytest.raises(ValueError):
        s.readouts(train)
    with pytest.raises(ValueError):
        s.readouts([])
