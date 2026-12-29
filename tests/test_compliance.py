"""Check the reduced angular derivative and a known elastic response."""

import math

import numpy as np
import pytest

from nanollm.workshop import compliance as m


class Identity:
    @staticmethod
    def step(z):
        return z

    @staticmethod
    def pull(g):
        return g


def toy():
    x = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    free = np.array([False, True, False])
    rim = np.array([False, False, True])
    frame = m.Coordinates(x, free, rim, np.array([[0.4, 1.3, -1.8]]), Identity())
    shift = np.array([-0.3, 0.88, 3.0])
    bias = 0.00063
    stiffness = 14560.0

    def compute(y):
        theta = math.atan2(y[2, 1], y[2, 0])
        delta = y[1] - x[1] - theta * shift
        energy = 0.5 * stiffness * (theta - bias) ** 2 + 15 * (delta @ delta)
        angular = stiffness * (theta - bias) - 30 * delta @ shift
        force = np.zeros_like(x)
        force[1] = -30 * delta
        force[2, :2] = -angular * np.array([-y[2, 1], y[2, 0]]) / (y[2, :2] @ y[2, :2])
        return energy, force

    return frame, compute, stiffness, bias, shift


def test_angular_derivative():
    t, compute, *_ = toy()
    q = np.array([-0.2, 0.1, 0.31, 0.57])

    def energy(a):
        return m.at(t, compute, a, 6.5).potential

    step = 1e-6
    numerical = [(energy(q + h) - energy(q - h)) / (2 * step) for h in step * np.eye(len(q))]
    point = m.at(t, compute, q, 6.5)
    np.testing.assert_allclose(point.gradient, numerical, atol=1e-8, rtol=1e-8)
    assert point.angle == pytest.approx(q[-1] / 200)
    assert np.array_equal(point.y[0], t.x[0])


def test_spring_with_prestress_and_recovery():
    t, compute, k, bias, d = toy()
    q = t.zeros()
    for load in (0, 1000, 0, -1000, 0):
        p, report = m.equilibrate(t, compute, q, load, 1e-6, 0.001)
        theta = bias + load / m.EV_TO_PN_NM / k
        assert p.close(1e-6, 0.001)
        assert p.angle == pytest.approx(theta, abs=1e-9)
        np.testing.assert_allclose(p.y[1], t.x[1] + theta * d, atol=1e-7)
        assert report["evaluations"] > 1
        assert report["drop_eV"] > 0
        q = p.q


def test_reject_large_angle_nonfinite_and_incomplete():
    t, compute, *_ = toy()
    a = t.zeros()
    a[-1] = 2.0
    with pytest.raises(ValueError, match="fixture"):
        t.position(a)
    with pytest.raises(ValueError, match="tolerance"):
        m.equilibrate(t, compute, t.zeros(), 10000, 1e-5, 0.01)
    with pytest.raises(ValueError, match="tolerance"):
        m.equilibrate(t, compute, t.zeros(), 0, float("nan"), 0.01)
    with pytest.raises(ValueError, match="force"):
        m.at(t, lambda y: (np.nan, y), t.zeros(), 0)
    with pytest.raises(ValueError, match="sites"):
        m.Coordinates(t.x, t.rim, t.rim, t.guide, t.metric)
