from dataclasses import replace

import numpy as np
import pytest

from nanollm.catalog import choices
from nanollm.features import KERNEL, fit_interactions, pair_basis
from nanollm.game import BearingDuel, Brief, duel, score
from nanollm.geometry import Tube
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM, metrics


def example():
    x = np.zeros((4, 3, 5))
    x[:, :, 0] = -5
    x[1:, :, 0] += 1
    x[0, 0, 0] -= 0.5
    x[1, :, 1] = -3
    x[2, :, 2] = -4
    x[3, :, 1:3] = (4, 3)
    x[2, 2, 4] = -0.8
    return x


def test_projection_units_and_worst_case():
    x = example()
    m = metrics(x)
    assert m.retained
    assert m.support_nn == pytest.approx(3 * EV_PER_ANGSTROM_TO_NN)
    assert m.peak_torque_pn_nm == pytest.approx(0.8 * EV_TO_PN_NM)
    assert m.barrier_mev == 500
    assert m.weakest_binding_ev == 4
    x[2, 1, 2] = 0.01
    assert metrics(x).support_nn < 0
    x[3, 2, 0] = 0
    assert not metrics(x).retained
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        metrics(x)


def test_one_turn_legality_symmetry_and_feasibility():
    shaft = Tube("A", 8, 17)
    legal = list(choices(shaft))
    a, b = legal[0], legal[-1]
    brief = Brief(shaft, 4, "smooth")
    good = metrics(example())
    bad = replace(good, support_nn=3.99, peak_torque_pn_nm=0.0)
    env = BearingDuel({**dict.fromkeys(legal, good), b: bad})
    with pytest.raises(RuntimeError):
        env.step(a, b)
    assert env.reset(brief) == tuple(legal)
    with pytest.raises(ValueError):
        env.step(a, next(choices(shaft, fresh=True)))
    reward, (x, y) = env.step(a, b)
    assert reward == (1, -1) == duel(y, x)[::-1] and duel(x, x) == (0, 0)
    assert score(brief, b, bad).cost < score(brief, a, good).cost
    with pytest.raises(RuntimeError):
        env.step(a, b)
    with pytest.raises(ValueError):
        Brief(shaft, float("nan"), "smooth")


def test_derivatives_for_forces_and_torque():
    a = np.array([[0.0, 1, 0, 0], [1.0, 0.5, 1, 1]])
    b = np.array([[3.3, 2.0, 1.0, 1], [8.4, 0.5, 0.0, 0]])
    center = (0, 0, 0)
    y = pair_basis(a, b, center, native=False)
    if KERNEL.exists():
        np.testing.assert_allclose(y, pair_basis(a, b, center, native=True), atol=1e-12)

    def energy(k, delta):
        x = a.copy()
        if k < 3:
            x[:, k] += delta
        else:
            c, s = np.cos(delta), np.sin(delta)
            x[:, :2] = a[:, :2] @ [[c, s], [-s, c]]
        return pair_basis(x, b, center, native=False)[0]

    for k in range(4):
        d = 1e-6
        numeric = (energy(k, -d) - energy(k, d)) / (2 * d)
        np.testing.assert_allclose(numeric, y[k + 1], rtol=1e-6, atol=1e-8)


def test_linear_head():
    x = np.random.default_rng(3).normal(size=(10, 4, 6, 5, 6))
    expected = np.arange(6.0)
    np.testing.assert_allclose(fit_interactions(x, x @ expected), expected, atol=1e-11)
    with pytest.raises(ValueError):
        fit_interactions(x * 0, x @ expected)


@pytest.mark.parametrize("native", [False, True])
def test_invalid_basis_inputs(native):
    if native and not KERNEL.exists():
        pytest.skip("Compile the optional pair library")
    a = np.array([[0.0, 1, 0, 0]])
    b = np.array([[3.0, 1, 0, 1]])
    for bad in [(np.nan, 0), (0, 0, np.inf), (), [0], [0] * 4, [[0], [1]]]:
        with pytest.raises(ValueError, match="center"):
            pair_basis(a, b, bad, native=native)
    for bad in ([[3, 1, 0, -1]], [[3, 1, 0, 0.5]], [[3, np.nan, 1, 1]]):
        with pytest.raises(ValueError, match="hydrogen"):
            pair_basis(a, bad, (0, 0), native=native)
    for gap in (0, 1e-31):
        with pytest.raises(ValueError, match="overlapping atoms"):
            pair_basis(a, [[gap, 1, 0, 1]], (0, 0), native=native)
