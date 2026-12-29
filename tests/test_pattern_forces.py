"""Multi-load interpolation and equivalence to the original signed fixed-load scan."""

import numpy as np
import pytest

from nanollm.workshop import pattern_forces as f


def toy():
    x = f.t.lag_grid()
    a = np.zeros((3, len(x), 8))
    a[:, :, 7] = 0.9
    a[:, :, 0] = 10 * x**2
    a[:, :, 4] = np.sin(x)
    a[:, :, 5] = -40 * x
    return x, a


def test_general_loads():
    x, a = toy()
    for part in ("pilot", "train", "test"):
        loads = np.array(f.costs.torques(part))
        out = f.interpolate(x, a, loads, 0.5)
        assert out.shape == (3, len(loads))
        expect = (-np.sin(loads / f.t.TORQUE / 40) * f.t.TORQUE - loads / 2) * 1000
        assert np.all(abs(out - expect) < 0.51)


def test_stops_and_zero():
    x, a = toy()
    a[0, len(x) // 2, 7] = 0.5
    a[1, :, 7] = 0.619
    a[2, :, 1] = 10
    out = f.interpolate(x, a, [925, -925], 0.5)
    assert out.tolist() == [[f.costs.encode(s)] * 2 for s in ("no seat", "gap", "support")]
    x, a = toy()
    a[2, :, 0] = np.where(abs(x) > 0.21, -100, 10 * x**2)
    a[2, (abs(x) > 0.182) & (abs(x) < 0.19), 7] = 0.59
    q = f.interpolate(x, a, [925, -925], 0.5)
    assert q[0].tolist() == q[2].tolist()
    a[1, :, 0] = -50 * x
    assert np.all(f.interpolate(x, a, [925, -925], 0.5)[1] == f.costs.encode("endpoint"))
    with pytest.raises(ValueError):
        f.interpolate(x, a, [925, 0], 0.5)
    with pytest.raises(ValueError):
        f.interpolate(x[:-1], a, [925, -925], 0.5)


def test_reproduce_both_brackets():
    x, a = toy()
    b = np.tile(a, (8, 1, 1))
    rng = np.random.default_rng(80)
    for j in range(len(b)):
        offset = rng.uniform(-0.21, 0.21)
        b[j, :, 0] = 10 * (x - offset) ** 2
        b[j, :, 5] = -40 * (x - offset)
    b[::4, len(x) // 2 - 20 : len(x) // 2 + 21, 0] = 50.0
    b[1::5, :, 7] = 0.614
    results = f.interpolate(x, b, [925, -925], 0.5)
    for i, sign in enumerate(f.t.SIGNS):
        reference = f.t.interpolate(x, b, sign, 0.5)
        assert results[:, i].tolist() == [f.costs.encode(q.entry()) for q in reference]


def test_direct_check():
    a = np.array([0, 1, f.costs.MIN])
    assert f.compare(a, a + np.array([0, -1, 0]))["different"] == 1
    for b in (a + 1, a + 2, a[:1]):
        with pytest.raises(ValueError):
            f.compare(a, b)


def test_no_change_in_location():
    mesh = f.meshes()[0]
    x = f.t.lag_grid()
    assert np.array_equal(f.coords(mesh, f.game.PILOT, 9.0, x), f.t.coordinates(mesh, 9.0, x))
    assert f.check() == f.t.settings()
    with pytest.raises(ValueError, match="Core"):
        f.field((75000, -5750, 5, 0), 9.0, x)
