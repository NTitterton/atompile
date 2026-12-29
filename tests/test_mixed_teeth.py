"""Recombine tooth sets and check composition without measuring contact forces."""

from __future__ import annotations

import numpy as np
import pytest

from nanollm.workshop import mixed_teeth as m


@pytest.fixture(scope="module")
def partition():
    return m.split()


@pytest.mark.parametrize(
    "bad", [[], [True] * 16, [963] * 16, [451] * 15, [451.0] * 16, [451] * 17, None, "0" * 16]
)
def test_bad(bad):
    with pytest.raises(ValueError):
        m.design(bad)


def test_periods():
    assert m.period([451] * 16) == 1
    assert m.period([451, 899] * 8) == 2
    assert m.period(m.MASKS * 4) == 4
    assert m.period(([451] * 7 + [707]) * 2) == 8
    assert m.period([451] * 15 + [707]) == 16
    assert m.decode(0) == (451,) * 16 and m.decode(2**32 - 1) == (899,) * 16
    for i in (-1, 2**32, True, None):
        with pytest.raises(ValueError):
            m.decode(i)


def test_graph_and_geometry(partition):
    info = m.locality(partition)
    assert info["common_sites"] == 9170
    assert info["common_bonds"] == 13581
    assert info["boundary"] == 96 and info["min_cross_A"] > 14.0
    old = m.rows.variant("H16", 963)
    for key in m.MASKS:
        q = m.design([key] * 16)
        known = m.rows.variant("H16", key)
        assert m.f.signature(q.teeth.part) == m.f.signature(known.part)
        assert np.array_equal(q.teeth.caps, known.caps)
        assert q.machine.follower.radius == old.part.radius
        assert q.description()["mass_mDa"] == m.MASS
        m.verify_atoms(q, partition)


def test_lateral_shift(partition):
    initial = m.design(m.decode(0))
    delta = m.moments(partition) / m.c.mass(initial.machine.follower.atoms)
    rng = np.random.default_rng(1993)
    for x in [3713335466, *map(int, rng.integers(0, 2**32, 5))]:
        q = m.design(m.decode(x))
        choice = [m.MASKS.index(k) for k in q.program]
        projected = m.total_shift(initial) + delta[np.arange(16), choice].sum(0)
        np.testing.assert_allclose(projected, m.total_shift(q), rtol=0, atol=1e-11)
        assert len(q.machine.follower.atoms) == 9362
        m.verify_atoms(q, partition)
    budget = m.balance(partition)
    assert budget["within"] == 4294949677
    assert budget["combined"]["violations"] == 17619
    assert budget["combined"]["worst"] == 3713335466
    assert budget["combined"]["max_over_A"] > 0.05
    assert budget["tooth_upper_A"] < 0.019 and budget["interior_upper_A"] < 0.038


def test_numeric_checks():
    with pytest.raises(ValueError):
        m.excess(np.zeros(2), np.zeros((16, 4, 2)), 0.05)
    with pytest.raises(ValueError):
        m.excess(np.array([0.01, 0.09]), np.zeros((16, 4, 2)), 0.05)
    with pytest.raises(ValueError):
        m.excess(np.ones(2), np.zeros((8, 4, 2)), 0.05)
    z = m.excess(np.array([0.01, 0.0]), np.zeros((16, 4, 2)), 0.05)
    assert z["pairs"] == z["violations"] == 0 and z["worst"] is None
