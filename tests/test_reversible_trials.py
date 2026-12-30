"""Check the actual grid and the assembly inventory without using a real contact."""

import numpy as np
import pytest

from nanollm.workshop import reversible_trials as t


def test_layout():
    meta = t.fields(t.digest(t.pick.PLAN))
    assert len(t.blocks(meta)) == len(meta["drawings"]) * 16
    assert t.location(0) == t.q.game.PILOT
    for d in [-50, 50]:
        assert t.location(d) == (81500 + d, -5750, 5, 0)
    for bad in [50.0, True, 1]:
        with pytest.raises(ValueError):
            t.location(bad)
    with pytest.raises(ValueError):
        t.fields("0" * 64)


def test_restore_order(monkeypatch):
    class Mock:
        def contacts(self, x):
            return x

    def invert(mesh, site, turns, lags, values, loads):
        assert len(lags) == 1401 and site == t.location(-50)
        assert np.array_equal(turns, values)
        assert tuple(loads) == (925, -925)
        ids = (turns * 1024).astype(int)
        return np.column_stack((ids, -ids)), 1e-9

    monkeypatch.setattr(t.o.f, "coords", lambda m, s, a, b: a[:, 0])
    monkeypatch.setattr(t.prior.grid, "bisect", invert)
    first = t.measure(Mock(), -50, 15, False)
    assert t.measure(Mock(), -50, 15, True) == first
    assert first["refined"] == [[i, -i] for i in range(15361, 16384, 4)]
    with pytest.raises(ValueError):
        t.measure(Mock(), -50, 16, False)
