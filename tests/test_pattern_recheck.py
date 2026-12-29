"""Check signs, phase and the independent finer lag search on a known control."""

import numpy as np
import pytest

from nanollm.workshop import pattern_recheck as r


class Parabola:
    follower = type("Rotor", (), {"period": 1.0})

    def poses(self, turn, beta, span, offset):
        return np.stack(np.broadcast_arrays(turn, beta), axis=-1)

    def contacts(self, poses):
        t, lag = poses[..., 0], poses[..., 1]
        fields = np.zeros((*lag.shape, 8))
        fields[..., 0] = 50 * lag**2
        fields[..., 5] = -100 * lag
        fields[..., 4] = fields[..., 5] * 0.5
        fields[..., 7] = np.where(t > 0, 0.9, 0.55)
        return fields


def test_signed_zeros():
    mesh = Parabola()
    location = (81500, -5750, 0, 1)
    turns = np.array([0, 1, 2, 3, 4])
    lags = r.t.lag_grid(True)
    loads = r.game.levels(887)
    fields = mesh.contacts(r.f.coords(mesh, location, turns[:, None], lags))
    measured, err = r.bisect(mesh, location, turns, lags, fields, loads)
    assert (measured[0] == r.c.MIN).all() and not measured[1:].any()
    assert err < 1e-6
    measured, err = r.bisect(mesh, location, turns[:1], lags, fields[:1], loads)
    assert (measured == r.c.MIN).all() and err == 0


def test_nominal():
    lib = r.t.parts.LIBRARY
    if not lib.exists():
        pytest.skip("Build the contact kernel first")
    mesh = r.f.p.assembly(r.game.NOMINAL["nominal-uniform"])[0]
    turns = np.array([0, 2, 6.125, 10.3125, 15.5])
    lag = r.t.lag_grid(True)
    target = r.a.scan.portion(mesh, turns, True)
    fields = mesh.contacts(r.f.coords(mesh, r.game.PILOT, turns[:, None], lag))
    readings, residual = r.bisect(mesh, r.game.PILOT, turns, lag, fields, [925, -925])
    assert residual <= 1e-5
    actual = [[r.c.encode(r.a.scan.checked(x).entry()) for x in row] for row in target]
    np.testing.assert_array_equal(readings, actual)
    assert r.binding("choices", "test")["bisections"] == 32
