"""The applied moment acts on the full output component in moving coordinates."""

import math

import numpy as np
import pytest

from nanollm.workshop import loaded_mesh as m


def toy():
    """Two saturated five-site rotors, with one anchored carbon 3 Å off axis."""
    x = np.array(
        [[0.0, 0, 0], [0.6, 0.6, 0.6], [0.6, -0.6, -0.6], [-0.6, 0.6, -0.6], [-0.6, -0.6, 0.6]]
    )
    z = np.array([6, 1, 1, 1, 1])
    a = m.Rotor(z, x + np.array([3.0, 0.0, 0.0]), np.array([[0, j] for j in range(1, 5)]), z == 6)
    return m.Fixture(a, a, np.array([20.0, 0.0, -5.75]))


def harmonic(x, k=10):
    def force(y):
        delta = y - x
        return 0.5 * k * float(np.sum(delta * delta)), -k * delta

    return force


def test_coordinate_gradient():
    frame = toy()
    random = np.random.default_rng(30)
    q = random.normal(0, 0.02, frame.zeros().shape)
    y = frame.positions(q)
    x = frame.positions(frame.zeros())
    np.testing.assert_array_equal(x[0], y[0])
    assert np.linalg.norm(y[frame.n] - frame.axis) == pytest.approx(3)
    change = m.Change(frame)
    potential = m.Potential(harmonic(x), frame, -925.0)
    _, g = potential(q)
    expected = change.pull(g)
    for j, v in enumerate(np.eye(len(q))):
        h = 1e-6 * change.step(v)
        a, _ = potential(q + h)
        b, _ = potential(q - h)
        assert (a - b) / 2e-6 == pytest.approx(expected[j], abs=1e-8)
    e, f = potential.compute(y)
    assert potential(q)[0] == pytest.approx(e + 925 / m.EV_TO_PN_NM * q[-1])
    assert g[-1] == pytest.approx(925 / m.EV_TO_PN_NM - m.moment(y[5:] - frame.axis, f[5:]))


@pytest.mark.parametrize("load", [-450.0, 0.0, 450.0])
def test_harmonic_equilibrium(load):
    frame = toy()
    x = frame.positions(frame.zeros())
    q, stats = m.minimize(harmonic(x), frame, m.Change(frame), load)
    assert stats["solved"]
    assert stats["evaluations"] == 2 + sum(stats[k]["evaluations"] for k in ("coarse", "refine"))
    # Only the moving hub site cannot return to zero force.
    assert q[-1] == pytest.approx(math.asin(load / (m.EV_TO_PN_NM * 10 * 3**2)), abs=2e-7)
    y = frame.positions(q)
    np.testing.assert_allclose(y[~frame.hub], x[~frame.hub], rtol=0, atol=1e-7)
    assert stats["drop_eV"] >= 0
    assert stats["refine"]["finish"] == "tolerance"


def test_bounds_are_not_physical_torque_support():
    frame = toy()
    x = frame.positions(frame.zeros())
    q, out = m.minimize(harmonic(x, k=1.0), frame, m.Change(frame), 925.0)
    assert q[-1] == pytest.approx(m.MAX_ROTATION)
    assert not out["solved"]


def test_bad_inputs():
    frame = toy()
    q = frame.zeros()
    x = frame.positions(q)
    with pytest.raises(ValueError):
        frame.positions(q[:-1])
    for v in (math.nan, 1001):
        with pytest.raises(ValueError):
            m.Potential(harmonic(x), frame, v)
    with pytest.raises(ValueError):
        m.Potential(lambda y: (0.0, np.full_like(y, math.inf)), frame, 1.0)(q)
