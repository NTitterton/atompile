"""Signed objective checks, including flat games and permutation invariance."""

import numpy as np
import pytest

from atompile import best_reply as b


def trial():
    rng = np.random.default_rng(2312)
    pay = rng.integers(100, 1000, (4, b.N, 8), dtype=np.int64) * b.g.c.DENOM
    limit = np.array([60, 720, 900, 1200], dtype=np.int64) * b.g.c.DENOM
    z = rng.normal(size=(4, b.N))
    return pay, limit, z, rng.normal(size=z.shape)


def test_soft_minimum():
    pay, limit, z, anchor = trial()
    gain, extra = b.incentives.graded(pay, limit, b.g.c.DENOM)
    p = np.exp(b.incentives.logp(z))
    conditional = (p[:, :, None] * (gain[:, :, None] + extra)).sum(1) / b.g.SCALE
    value = -b.ADV * np.log(np.exp(-conditional / b.ADV).mean(1))
    out = b.evaluate(pay, limit, z, anchor, "reply")
    floor = b.evaluate(pay, limit, z, anchor, "floor")
    np.testing.assert_allclose(value, b.PENALTY * out["kl"] - out["loss"], atol=1e-13)
    assert out["guaranteed"][0] == 0
    assert out["tester_kl"][0] == pytest.approx(0, abs=1e-15)
    assert (out["tester_kl"][1:] > 0).all()
    assert not floor["tester_kl"].any()
    np.testing.assert_allclose(floor["reward"], out["guaranteed"])
    assert (value >= floor["reward"] - 1e-13).all() and (value <= conditional.mean(1) + 1e-13).all()


def test_same_game():
    pay, limit, z, anchor = trial()
    for role in b.ROLES:
        expected = b.evaluate(pay, limit, z, anchor, role)
        got = b.evaluate(pay[:, ::-1, ::-1], limit, z[:, ::-1], anchor[:, ::-1], role)
        for k in expected:
            np.testing.assert_allclose(got[k], expected[k], atol=1e-12)
    for bad in [z[:, 1:], z.astype(np.float32), np.full_like(z, np.nan)]:
        with pytest.raises(ValueError):
            b.evaluate(pay, limit, bad, anchor, "floor")
    with pytest.raises(ValueError):
        b.evaluate(pay, limit, z, anchor, "tester")
