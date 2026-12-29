"""Physical action order, controls and exact ties under a change of presentation."""

import numpy as np
import pytest

from atompile import exchange_strategy as a


def examples():
    key = "a" * 64
    pieces = [
        [-1, [1, 2], 0, 120, -2, 2],
        [-1, [3, 4], 60, 146, 17, 14],
        [1, [8, 9], 85, 157, 12, 72],
        [1, [10, 11], 180, 129, -6, 42],
    ]
    chains = sorted(pieces, key=lambda ch: a.api.order(key, *ch[:2]))
    i, j, k, last = [chains.index(c) for c in pieces]
    rows = [
        dict(
            id="a", parent=key, chains=chains, pairs=[[i, last], [j, k], [j, last]], screen="B+++"
        ),
        dict(id="b", parent=key, chains=chains, pairs=[[i, k], [j, last]], screen="+C+"),
    ]
    x = np.zeros((3, 16), dtype=np.int64)
    x[0, :] = [500, 500, 370, 500, 500, 600, 800, 900] * 2
    x[1, :] = 370
    x[2, :] = a.t.FAILED
    y = np.full((2, 16), 123, dtype=np.int64)
    y[:, 8:] = 99999
    return rows, [x, y]


def test_pairs_and_reversal():
    row = examples()[0][0]
    a.api.check(row)
    z = np.zeros(4)
    i, j = row["pairs"][0]
    z[i] = 100
    z[j] = -1
    other = row["pairs"][1][1]
    z[other] = 2
    assert a.joint(z, row["pairs"]).tolist() == [99.0, 2.0, -1.0]
    assert a.joint(z[::-1], row["pairs"], reverse=True).tolist() == [99.0, 2.0, -1.0]
    for invalid in ([[i, i]], [[i, 4]], [[0, True, 3]], []):
        with pytest.raises(ValueError):
            a.joint(z, invalid)
    assert a.choices([row], np.zeros((1, a.WIDTH))) == [0]


def test_linear_reference():
    rows, gains = examples()
    # Replicate the complete normal equations with an explicit intercept.
    x = np.vstack([a.features(row) for row in rows])
    assert x.shape == (5, 18)
    assert np.all(x[:, 0] == 2) and np.all(x[:, 7] == 2)
    weights = np.array([1 / 3, 1 / 3, 1 / 3, 1 / 2, 1 / 2])
    where = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x - where) ** 2, axis=0, weights=weights))
    keep = x.max(axis=0) > x.min(axis=0)
    matrix = np.column_stack((np.ones(5), ((x - where)[:, keep] / std[keep])))
    y = np.array([370 / 2370, 370 / 2370, -1, 123 / 2123, 123 / 2123])
    coef = np.linalg.solve(
        matrix.T @ np.diag(weights) @ matrix + np.diag([0] + [1] * int(keep.sum())),
        matrix.T @ (weights * y),
    )
    result, chosen = a.controls(rows, gains, rows)
    np.testing.assert_allclose(coef[1:], np.array(result["slopes"])[keep], atol=1e-12)
    assert abs(coef[0] - result["intercept"]) < 1e-12
    assert chosen["estimate"] == [1, 0] and chosen["binned"] == [1, 0]
    assert chosen["first"] == [0, 0] and chosen["linear"] == [
        int((matrix[:3] @ coef).argmax()),
        int((matrix[3:] @ coef).argmax()),
    ]


def test_labels_and_payoffs():
    rows, gains = examples()
    best, active = a.supervised(gains[0])
    assert active and best.tolist() == [True, True, False]
    assert not a.supervised(gains[1])[1]
    cfg = dict(tester_kl=0.05, designer_kl=0.025)
    assert a.metrics(rows[0], gains[0], np.zeros(4), cfg)["loss"] == pytest.approx(np.log(3.0))
    with pytest.raises(ValueError):
        a.metrics(rows[1], gains[1], np.zeros(4), cfg)
    z = np.zeros((2, 4))
    q = a.metrics(rows[0], gains[0], z[0], cfg, z[1], np.zeros(8))
    assert q["reward"] == pytest.approx(a.t.game(gains[0]).mean())
    assert a.describe(rows, gains, z)["oracle_match"] == 2


def test_order_and_tester():
    schedule = dict(supervised_epochs=4, game_epochs=6, batch=16)
    split = a.split(np.arange(45), a.t.SEEDS[0], 3, True, schedule)
    assert list(map(len, split)) == [16, 16, 13]
    assert sorted(np.concatenate(split)) == list(range(45))
    for bad in (np.arange(0), np.array([1, 1])):
        with pytest.raises(ValueError):
            a.split(bad, a.t.SEEDS[0], 0, False, schedule)
    assert np.all(a.test_logits(np.ones((3, 8)), np.ones((3, 8))) == 0)
