"""Properties of the CPU-only policy and loss reconstruction."""

import math

import numpy as np
import pytest

from atompile import inspection_fit as a


def test_center_and_any_masked_logit():
    rng = np.random.default_rng(21)
    raw = rng.normal(size=(4, 128)).astype(np.float32)
    before = np.zeros_like(raw)
    hazard = np.zeros((4, 48, 128), np.int64)
    allowed = np.zeros_like(raw, dtype=bool)
    allowed[:, 4:8] = True
    allowed[0, 5:8] = False
    result = a.policy(raw, before, hazard, allowed)
    raw[~allowed] = 5000
    other = a.policy(raw, before, hazard, allowed)
    np.testing.assert_array_equal(other.mass, result.mass)
    assert np.all(result.mass[0, :, 4] == 1.0)
    assert np.all(result.mass[:, :, 0] == 0.0)
    np.testing.assert_allclose(result.mass.sum(2), 1.0)
    allowed[0] = False
    with pytest.raises(ValueError):
        a.policy(raw, before, hazard, allowed)


def test_proposal_changes_best_probe():
    raw = np.zeros((1, 128), np.float32)
    prior = np.zeros((1, 48, 128), np.int64)
    prior[0, 2, 7] = a.p.r.SCALE
    prior[0, 3, 6] = a.p.r.SCALE
    legal = raw.astype(bool)
    legal[:, 6:8] = True
    q = a.policy(raw, raw, prior, legal)
    assert q.mass[0, 2].argmax() == 7 and q.mass[0, 3].argmax() == 6
    assert q.mass[0, 2, 7] == pytest.approx(1 / (1 + math.exp(-2)))
    assert q.mass[0, 5, 7] == 0.5
    assert np.all(q.correction == 0.0)


def test_legal_teaching_with_no_demonstration():
    raw = np.zeros((2, 48), np.float32)
    prior = np.zeros_like(raw, dtype=np.int64)
    v = a.policy(raw, raw, prior)
    subset = np.zeros_like(raw, dtype=bool)
    subset[1, :2] = True
    costs, gradient = a.cross(v, subset)
    assert costs[0] == 0.0
    assert costs[1] == pytest.approx(math.log(48))
    assert np.all(gradient[0] == 0.0)
    assert np.all(gradient[1, :2] < 0.0) and np.all(gradient[1, 2:] > 0.0)
