"""Recompute cyclic triples, ridge penalties and credits in independent ways."""

import itertools
from collections import Counter

import numpy as np
import pytest

from atompile import brake_tasks as t


def test_pack():
    y = np.zeros(t.SHAPE, np.int64)
    y[14, 7, 12] = 8_000_000
    a = t.pack(y)
    assert np.array_equal(t.unpack(a), y)
    with pytest.raises(ValueError):
        t.unpack(a[:-4])
    y[0, 15, 10] = 8_000_001
    with pytest.raises(ValueError):
        t.pack(y)
    with pytest.raises(ValueError):
        t.pack(y.astype(np.float64))
    with pytest.raises(ValueError):
        t.pack(y[:2])


def test_triple_index():
    w = "0123312203110001"
    labels = list(map("".join, itertools.product("0123", repeat=3)))
    hist = Counter((w + w)[i : i + 3] for i in range(16))
    names = [w[j:] + w[:j] for j in range(16)]
    rows = t.triples(names)
    assert rows.tolist() == [[hist[k] for k in labels]] * 16
    assert t.triples(["0" * 16]).tolist() == [[16] + 63 * [0]]
    with pytest.raises(ValueError):
        t.triples(["XX"])


def test_ridge_and_translation():
    rng = np.random.default_rng(925)
    weights = rng.multinomial(16, np.ones(64) / 64, size=(64, 16))
    values = rng.integers(4_000_000, 81_000_000, size=(64, 16))
    observed = t.fit(weights, values)
    x = (weights - weights.mean(1, keepdims=True)).reshape(-1, 64)
    y = (values - values.mean(1, keepdims=True)).ravel()
    augmented = np.vstack([x, 4 * np.eye(64)])
    rhs = np.concatenate([y, np.zeros(64)])
    beta = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
    np.testing.assert_allclose(observed / t.UNIT, beta, rtol=0, atol=1.0e-6)
    assert np.array_equal(observed, t.fit(weights, values + np.arange(64)[:, None]))
    with pytest.raises(ValueError):
        t.fit(weights, values[:, 1:])


def test_controls_and_ties():
    drafts = ["XY" + "0" * 14, "0" * 14 + "XY"]
    stats = dict(
        triples=[0] * 64,
        constant=[2, 2] + [1] * 14,
        position=[[0] * 16 for _ in range(120)],
        ridge=t.RIDGE,
        unit=t.UNIT,
    )
    stats["position"][119][15] = 1
    assert t.controls(drafts, stats) == dict(
        zero=["00", "00"], constant=["00", "00"], position=["00", "33"], local=["00", "00"]
    )
    stats["triples"][int("011", 4)] = 1
    assert t.controls(drafts, stats)["local"] == ["11", "11"]


def test_matrix_uses_physical_order():
    question = "X" + "0" * 14 + "Y"
    rows = {}
    for a, b in itertools.product(range(4), repeat=2):
        w = str(a) + "0" * 14 + str(b)
        mask = 1 << (8 * (4 * a + b) + 3)
        rows[w] = t.score.Result((mask,) * 5, np.array([[12, 8, 6]], np.int64), "a" * 64)
    result = t.matrix([question], rows)
    np.testing.assert_array_equal(result[0], 500_000 * np.eye(16, dtype=np.int64))


def test_if_committed():
    if not t.p.TASKS.exists():
        pytest.skip("Collect the training simulations first")
    doc, drafts, table = t.locked(t.digest(t.p.TASKS))
    assert table.shape == t.SHAPE
    assert t.train(drafts["train"], table) == doc["model"]
    for split in ("test", "repeat"):
        assert t.controls(drafts[split], doc["model"]) == doc["controls"][split]
