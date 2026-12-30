"""Fixed progress with a nonuniform metric and a known quadratic minimum."""

from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import shape_planes as p


class Transform:
    def __init__(self, n):
        self.t = np.diag(np.linspace(1, 2, n))
        self.t[0, 1] = 0.35

    def step(self, v):
        return self.t @ v

    def pull(self, v):
        return self.t.T @ v


def test_tangent():
    rng = np.random.default_rng(71)
    for n in [3, 24, 51]:
        d = rng.normal(size=n)
        a, b = rng.normal(size=(2, n))
        t = p.Plane(Transform(n), d)
        assert abs(t.step(a) @ d) < 1e-12
        assert abs(t.pull(b) @ t.normal) < 1e-12
        assert t.step(a) @ b == pytest.approx(a @ t.pull(b), abs=1e-12)
        assert np.allclose(t.pull(d), 0, atol=1e-12)
    with pytest.raises(ValueError):
        p.Plane(Transform(3), np.zeros(3))


def test_quadratic_knot():
    x = np.zeros((2, 3))
    frame = SimpleNamespace(x=x, hub=np.array([True, False]))
    diagonal = np.array([2.0, 8.0, 1.0])
    a = x.copy()
    b = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 0.0]])

    def compute(y):
        return float(np.sum(y**2 * diagonal) / 2), -diagonal * y

    for index in (1, 4, 7):
        y, e, f, trace = p.knot(compute, frame, Transform(3), a, b, index)
        assert np.array_equal(y[0], x[0])
        assert np.allclose(y[1], np.array([3.2, 0.8, 0.0]) * index / 8, rtol=0, atol=2e-6)
        assert e < compute(p.shape.blend(a, b, index / 8))[0]
        assert f[1, 0] == pytest.approx(f[1, 1], abs=2e-6)
        assert trace["refine"]["finish"] == "tolerance"
    with pytest.raises(ValueError):
        p.knot(compute, frame, Transform(3), a, b, 8)
    b[0, 0] = 0.01
    with pytest.raises(ValueError):
        p.knot(compute, frame, Transform(3), a, b, 2)
