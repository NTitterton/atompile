"""Use the loaded positions as starting values and the drawing for the fixed metric."""

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import released_rims as a


def setup(monkeypatch, stop=None):
    z = np.array([6, 1, 6, 6])
    x = np.array([[1.0, 0, 1], [11.6, 0, 0], [12, 0, 0], [9, 1, -1]])
    b = a.h.mesh.Body(
        z, x, np.array([[0, 1], [1, 3], [3, 2]]), np.array([True, False, False, True])
    )
    y = x.copy()
    y[2, 1] += 0.23
    engine = SimpleNamespace(version=a.pair.VERSION, compute=lambda pos: (-1.0, pos.copy()))

    def forces(sim, parts, path):
        assert np.array_equal(np.vstack([part.xyz for part in parts]), y[[0, 3, 1, 2]])
        return contextlib.nullcontext(engine)

    def relax(compute, frame, metric, start, load, *, target):
        if stop:
            raise ValueError(stop)
        assert np.array_equal(start, y[frame.order])
        assert np.array_equal(frame.x, x[frame.order])
        assert load == 0 and target == 1e-6 and metric == 1
        return start.copy(), *compute(start), dict(test=True)

    monkeypatch.setattr(a.controls.stationary, "forces", forces)
    monkeypatch.setattr(a.free, "relax", relax)
    monkeypatch.setattr(a.solve, "driver_metric", lambda f: 1)
    return b, y


def test_from_distorted_state(monkeypatch):
    b, y = setup(monkeypatch)
    rec = a.release(None, None, b, y)
    assert rec["stop"] is None
    saved = rec["result"]
    assert saved["fresh_eV_A"] == 0 and saved["fresh_eV"] == 0
    assert np.array_equal(np.array(saved["atoms"]), np.column_stack([y, y]))
    y[0, 1] += 0.01
    with pytest.raises(ValueError):
        a.release(None, None, b, y)


def test_numerical_stops(monkeypatch):
    b, y = setup(monkeypatch, "Non-finite energy")
    assert a.release(None, None, b, y) == dict(result=None, stop="Non-finite energy")
    b, y = setup(monkeypatch, "unrecognized")
    with pytest.raises(ValueError, match="unrecognized"):
        a.release(None, None, b, y)
