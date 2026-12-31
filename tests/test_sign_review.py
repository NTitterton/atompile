import numpy as np
import pytest

from atompile import sign_review as a


def test_one_label_per_view():
    training = a.p.build()["training"]
    bank = a.lessons(training)
    raw = np.array([r["targets"] for r in training])
    for b, y in ((bank.y, raw), (bank.m, a.rules.readouts(training)[0])):
        expected = np.repeat(y[:, None, :], 4, axis=1)
        np.testing.assert_array_equal(a.rules.physical(b), expected)
    with pytest.raises(ValueError):
        a.lessons(training[:30])
    training[0]["targets"][0] = 12
    with pytest.raises(ValueError):
        a.lessons(training)


def test_fair_game_and_adversary():
    n, D = 3, a.p.COLS
    bank = a.Bank(np.zeros((n, D)), np.zeros((n, D)))
    z = np.zeros((n, a.COLS), np.float32)
    idx = np.arange(n)
    cfg = a.p.settings()["optimizer"]
    metrics, g = a.replay(bank, idx, z, z, cfg, "league", anchors=(z, z))
    np.testing.assert_allclose(
        metrics[:, :6], np.tile([0.25, -0.25, 0.25, 0.25, 0.25, 0.25], (n, 1))
    )
    np.testing.assert_allclose(metrics[:, 6:], 0)
    np.testing.assert_allclose(g[:, 16:], 0, atol=1e-10)
    z1 = z.copy()
    z1[:, 1] = 4
    metrics, g = a.replay(bank, idx, z1, z, cfg, "league", anchors=(z, z))
    assert (metrics[:, 2] > 0.25).all() and (metrics[:, 6] > 0).all()
    assert (g[:, 17] < 0).all() and (g[:, 19] > 0).all()
    _, fixed = a.replay(bank, idx, z1, z, cfg, "fixed", anchors=(z, z))
    np.testing.assert_allclose(fixed[:, 16:], 0, atol=1e-10)


def test_derivative_from_independent_perturbations():
    rng = np.random.default_rng(359)
    n = 9
    idx = np.arange(n)
    x = (rng.integers(-40, 40, (n, a.COLS)) / 16).astype(np.float32)
    base = 0.5 * x
    bank = a.Bank(rng.normal(size=(n, 8)), rng.integers(0, 2, (n, 8)).astype(np.float64))
    cfg = a.p.settings()["optimizer"]
    step = 2**-9
    for mode in a.p.STAGES:
        ref = None if mode == "supervised" else (x * 0.75, base)

        def evaluate(z, mode=mode, ref=ref):
            return a.replay(bank, idx, z, base, cfg, mode, anchors=ref)

        _, g = evaluate(x)
        for pos in (0, 1, 6, 13, 16, 17, 24, 31):
            # Only the objective owned by that player. Opponents are detached.
            dz = np.zeros_like(x)
            dz[:, pos] = step
            j = pos // 16
            fd = (evaluate(x + dz)[0][:, j] - evaluate(x - dz)[0][:, j]) / (2 * step * n)
            np.testing.assert_allclose(g[:, pos], fd, rtol=2e-4, atol=2e-8)


def test_reject_wrong_inputs():
    z = np.zeros((2, 32), np.float32)
    with pytest.raises(ValueError):
        a.policies(z, z, np.zeros((2, 7)))
    with pytest.raises(ValueError):
        a.split(z[:, :16])
    with pytest.raises(ValueError):
        a.split(z.astype(np.float64))
    z[1, 3] = np.nan
    with pytest.raises(ValueError):
        a.split(z)
