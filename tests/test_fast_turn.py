"""Analytic tests for the fast model. Never open any direct cycle measurements."""

from dataclasses import replace

import numpy as np
import pytest

from nanollm.gears import fast_turn as ft


def surface(*, varying=False):
    m = ft.Pair(np.pi / 4, np.pi / 8, 16, 80.0)
    u = np.arange(m.pitches * ft.STEPS)[:, None] / ft.STEPS
    e = ft.DEVIATION[None, :]
    energy = 40 * e**2
    de = 80 * e
    dq = 0
    if varying:
        w = 2 * np.pi / m.pitches
        energy = energy + np.sin(w * u) * (1.0 + e)
        de = de + np.sin(w * u)
        dq = w * np.cos(w * u) * (1.0 + e)
    z = np.zeros((len(u), e.shape[1], 8))
    z[..., 0] = energy
    z[..., 1] = 0.25
    z[..., 3] = -0.8
    z[..., 4] = -(dq + de) / m.a
    z[..., 5] = -de / m.b
    z[..., 7] = 0.85
    return m, z


def test_recovers_nodes_and_two_gradients():
    m, z = surface(varying=True)
    f = ft.Screen(m, 48.0, z)
    q, e = np.meshgrid(np.arange(len(z)) / ft.STEPS, ft.DEVIATION, indexing="ij")
    points = np.stack([q, e], axis=-1).reshape(-1, 2)
    expected = z[..., [0, 4, 5, 1, 3, 7]].reshape(-1, 6)
    expected[:, 1] *= -1
    assert np.allclose(f.inspect(points), expected, atol=2e-12, rtol=1e-13)
    p = np.array([[-12.2, 0.03], [0.45, -0.155], [15.99, 0.097], [-0.0001, 0.010]])
    current = f.inspect(p)
    assert np.allclose(current, f.inspect(p + [16.0, 0.0]), atol=1e-11, rtol=0)
    for k in (0, 1):
        move = np.eye(2)[k] * 1e-6
        slope = (f.inspect(p + move)[:, 0] - f.inspect(p - move)[:, 0]) / 2e-6
        actual = (m.b * current[:, 2] + m.a * current[:, 1]) if k == 0 else -m.b * current[:, 2]
        assert np.allclose(slope, actual, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("load", [-810, -360, 360, 810])
def test_analytic_damping_both_directions(load):
    pair, field = surface()
    f = ft.Screen(pair, 80.0, field)
    a = f.drive(load, 36)
    b = f.drive(load, 36, ticks=ft.TICKS * 2)
    at = load / ft.EV_TO_PN_NM * pair.b / 80
    assert a[0] == b[0] == 3
    assert a[1] == 8192 and a[2] == 1
    assert abs(a[3] - at) < 1e-7
    assert abs(a[4] - abs(at)) < 1e-5
    assert abs(a[5] - 1) < 3e-5
    assert a[9] == pytest.approx(1, abs=2e-5)
    # For this deliberately low inertia, verify convergence to the analytic work.
    # A conserved discrete energy balance alone would miss an inaccurate work estimate.
    c = f.drive(load, 36, ticks=ft.TICKS * 4)
    exact = abs(load) * pair.b * pair.pitches / ft.EV_TO_PN_NM
    x, y, z = [abs(t[11] / exact - 1) for t in (a, b, c)]
    assert a[8] < 1e-6 and x < 0.014 and z < 0.001
    assert 0.24 < y / x < 0.27 and 0.24 < z / y < 0.27
    assert abs((4 * c[11] - b[11]) / 3 - exact) < 2e-5 * exact
    assert a[6] > 0 and a[7] == 0.85
    cold = f.drive(load, 36, cold=True)
    assert cold[1] == 8448 and cold[0] == 3
    assert abs(cold[3]) < 1e-7 and cold[8] < 1e-5


def test_invalid_start_collision_slip_and_bounds():
    pair, field = surface()
    z = field.copy()
    z[..., 7] = 0.55
    assert not ft.Screen(pair, 48.0, z).drive(360, 18).any()
    z[..., 7] = 0.61
    d = ft.Screen(pair, 48.0, z).drive(360, 18)
    assert d[0] == 1 and d[1] == d[9] == 0
    z = field.copy()
    z[3:, :, :6] = 0
    slip = ft.Screen(pair, 48, z).drive(810, 54)
    assert slip[0] == 2 and slip[9] == 0 and slip[4] == 0.36
    with pytest.raises(ValueError):
        ft.Screen(replace(pair, pitches=12), 48, field)
    with pytest.raises(ValueError):
        ft.Screen(pair, 48, field[:, :, :6])
    f = ft.Screen(pair, 48, field)
    for pose in [[[0, 0.361]], [[0, np.nan]], [[2000, 0.1]], [[1, 2, 3]]]:
        with pytest.raises(ValueError):
            f.inspect(pose)
    for ticks in [0, 8192, 101, True]:
        with pytest.raises(ValueError):
            f.drive(360, 18, ticks=ticks)
    with pytest.raises(ValueError):
        f.drive(0, 18)
    f.data = f.data[:2]
    with pytest.raises(ValueError):
        f.drive(360, 18)


def test_interpolated_offsets_and_clamp():
    grid = np.zeros((25, 13, 12, 49, 8), np.float32)
    for i in range(25):
        for j in range(13):
            grid[i, j] = 3 * i + 5 * j
    assert np.allclose(ft.mix(grid, 0.5, 0.75), 5.25)
    assert np.allclose(ft.mix(grid, -0.2, 12.1), 60)
    with pytest.raises(ValueError):
        ft.mix(grid, 26, 1)
