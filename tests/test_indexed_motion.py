"""Compare derivative identities, a uniformly loaded spring and native bounds."""

import numpy as np
import pytest

from nanollm.workshop import indexed_motion as sim

PA, PB = np.pi / 4, np.pi / 8


def smooth(cross):
    m, n, d = sim.shape(4, 5)
    a = np.arange(m)[:, None] * 16 / m
    e = np.linspace(-0.35, 0.35, n)[None, :]
    energy = 50 * e**2 + cross * np.cos(a * np.pi) * (1 + 0.5 * e)
    de = 100 * e + cross * 0.5 * np.cos(a * np.pi)
    dq = -cross * np.pi * np.sin(a * np.pi) * (1 + 0.5 * e)
    x = np.zeros((m, n, d))
    x[:, :, 0] = energy
    x[:, :, 4] = -(dq + de) / PA
    x[:, :, 5] = -de / PB
    x[:, :, 2] = -(x[:, :, 4] + x[:, :, 5]) / 81.5
    x[:, :, 6:] = 1.2
    return x


def test_field_and_periodic_seam():
    raw = smooth(0.7)
    keep = raw.copy()
    mesh = sim.convert(raw)
    assert not mesh.flags.writeable
    q = np.array([[0, 0], [1, 0.15], [0.0625, -0.03], [15.984375, -0.08], [15, 0.35]])
    i = (q[:, 0] * 64).astype(int)
    j = np.round(q[:, 1] * 200 + 70).astype(int)
    nodes = keep[i, j]
    expected = np.column_stack(
        (nodes[:, 0], nodes[:, 4:6], np.linalg.norm(nodes[:, 1:4], axis=1), nodes[:, 7])
    )
    np.testing.assert_allclose(sim.points(mesh, q), expected, atol=1e-11)
    np.testing.assert_allclose(sim.points(mesh, q - [16, 0]), expected, atol=1e-11)
    off = np.array([[-0.000001, 0.017], [-0.15591, -0.016], [16.15591, 0.114], [4.531, 0.1231]])
    observed = sim.points(mesh, off)

    def slope(axis):
        h = np.eye(2)[axis] * 1e-7
        return (sim.points(mesh, off + h)[:, 0] - sim.points(mesh, off - h)[:, 0]) / (2e-7)

    np.testing.assert_allclose(slope(0), PB * observed[:, 2] - PA * observed[:, 1], atol=1e-7)
    np.testing.assert_allclose(slope(1), -PB * observed[:, 2], atol=1e-7)


def test_loaded_constant_rate():
    table = sim.convert(smooth(0))
    args = np.array([350.0, 950.0, 925 / sim.t.TORQUE, sim.t.FORCE, sim.t.TORQUE])
    codes = [0, 1, 4, 5, 12, 13, 124, 125]
    outputs = sim.drive(table, args, 5, codes)
    np.testing.assert_array_equal(outputs[:, 0], 1.0)
    np.testing.assert_allclose(
        outputs[:, 1], np.tile([1.0, -1.0], 4) * args[2] * PB / 100, atol=4e-7
    )
    np.testing.assert_allclose(outputs[:, 2:5], 1.0, atol=1e-5)
    np.testing.assert_allclose(outputs[:, 11], 925.0, atol=0.004)
    assert max(outputs[:, 9]) < 1e-5 and np.min(outputs[:, 10]) > 0.999
    reversed_order = sim.drive(table, args, 5, codes[::-1])
    np.testing.assert_array_equal(reversed_order, outputs[::-1])
    cold = sim.drive(table, args, 20, [2, 3, 6, 7])
    assert (cold[:, 0] == 1).all()
    np.testing.assert_allclose(cold[::2], cold[1::2], atol=1.0e-5, rtol=1.0e-6)


def test_sparse_add_and_stride():
    base = np.zeros((64, 701, 8))
    base[:, :, 6:] = 1000
    rows = np.array([[0, 1, 40], [1, 1, 0], [0, 14, 40], [4, 2, 2], [16, 7, 15]], np.int32)
    patch = np.ones((len(rows), 4, 8))
    patch *= np.arange(1.0, 5.0)[None, :, None]
    parts = [(base, rows, patch)] * 64
    grid = sim.combine(parts, "0123012301230123", 16, 5)
    assert grid.shape == sim.shape(16, 5)
    assert grid[0, 8].tolist() == [5.0] * 6 + [2.0] * 2
    assert grid[1, 3].tolist() == [4.0] * 8
    assert np.count_nonzero(grid[:, :, 0]) == 128
    rows[-1, 1] = 16
    with pytest.raises(ValueError, match="index"):
        sim.combine(parts, "0" * 16, 16, 5)


def test_grid_limits():
    raw = smooth(0.5)
    raw[3, 5, 7] = np.nan
    with pytest.raises(ValueError):
        sim.convert(raw)
    table = sim.convert(smooth(0))
    for poses in ([[0, 0.351]], [[np.nan, 0]], [[-1e9, 0]], [[3]]):
        with pytest.raises(ValueError):
            sim.points(table, poses)
    for codes in ([-1], [np.uint64(2**32)], [128], [1.5], []):
        with pytest.raises(ValueError):
            sim.drive(table, np.ones(5), 5, codes)
    with pytest.raises(ValueError):
        sim.drive(table, np.array([3.0, 4.0, 3.0, 0.0, 8.0]), 5, [1])
    with pytest.raises(ValueError):
        sim.shape(5, 5)
    with pytest.raises(ValueError):
        sim.points(table[:500], [[0, 0]])
