"""Check every local energy derivative and periodic image against independent finite fragments."""

import importlib
import itertools
from pathlib import Path

import numpy as np
import pytest

from nanollm import hydrogen as h


@pytest.fixture(scope="module")
def kernel():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        b = importlib.import_module("hydrogen_basis")
        b.settings()
        with b.kernel() as fn:
            yield b, fn


def native(kernel, z, x, cell=None, pbc=None):
    b, fn = kernel
    return b.design(
        fn,
        np.array([len(z)]),
        np.array(z),
        np.array(x, dtype=float),
        np.zeros((1, 3), bool) if pbc is None else np.asarray([pbc]),
        np.zeros((1, 3, 3)) if cell is None else np.asarray([cell]),
    )


def test_potential_force_angular_and_rigid_motion(kernel):
    z = np.array([6, 1, 6, 1, 1, 6, 1, 1])
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.09, 0.05, 0.12],
            [1.68, 0.73, 0.32],
            [-0.43, 0.88, 0.22],
            [1.29, 1.51, 0.67],
            [1.98, -0.66, 0.3],
            [-1.33, -0.26, 0.0],
            [1.1, 0.61, -0.57],
        ]
    )
    ref = native(kernel, z, x)
    rng = np.random.default_rng(382)
    rotate, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotate[:, 1] *= -np.sign(np.linalg.det(rotate))
    w = h.Hydrogen(tuple(rng.normal(size=h.WIDTH)))
    for row, i in enumerate(np.flatnonzero(z == 1)):
        energy, force = h.features(z, x, i)
        assert np.allclose(ref[row], force, atol=5e-13, rtol=1e-13)
        u, r = h.features(z, x @ rotate + np.array([21.0, 4.0, 6.0]), i)
        assert np.allclose(energy, u, atol=2e-13, rtol=1e-13)
        assert np.allclose(force, rotate @ r, atol=2e-12, rtol=1e-13)
        order = rng.permutation(len(x))
        a, b = h.features(z[order], x[order], int(np.where(order == i)[0][0]))
        assert np.allclose(energy, a) and np.allclose(force, b)
        step = 1e-6
        for k, d in enumerate(np.eye(3)):
            small = x.copy()
            small[i] -= d * step
            big = x.copy()
            big[i] += d * step
            numeric = (h.features(z, small, i)[0] - h.features(z, big, i)[0]) / (2 * step)
            assert np.allclose(numeric, force[k], atol=2e-8, rtol=2e-8)
            assert w.change(z, x, i, d * step) == pytest.approx(
                -w.force(z, x, i)[k] * step, rel=1e-4, abs=1.0e-9
            )
    assert np.max(np.abs(ref[:, :, 50:74])) > 0
    assert np.max(np.abs(ref[:, :, 74:98])) > 0
    assert np.max(np.abs(ref[:, :, 98:])) > 0


def test_periodic_rotation_and_images(kernel):
    z = np.array([1, 6, 6, 1])
    x = np.array([[0.1, 0.04, 0.73], [1.25, 0, 0.68], [1.95, 0.90, -0.24], [1.61, -0.39, 1.69]])
    lattice = np.array([[2.77, 0.0, 0.0], [-1.12, 3.24, 0.0], [0.97, 0.43, 2.82]])
    for pbc in [[1, 1, 1], [0, 1, 0], [0, 1, 1]]:
        actual = native(kernel, z, x, lattice, pbc)
        padded = [
            i for i in itertools.product(*[range(-4, 5) if b else [0] for b in pbc]) if any(i)
        ]
        copies = np.vstack([x, *[x + v @ lattice for v in np.asarray(padded)]])
        expanded = np.tile(z, len(padded) + 1)
        for row, i in enumerate((0, 3)):
            e, f = h.features(expanded, copies, i)
            assert np.isfinite(e).all() and np.allclose(actual[row], f, atol=2e-12, rtol=2e-12)
        y = x.copy()
        y[0] += np.array(pbc) @ lattice
        assert np.allclose(native(kernel, z, y, lattice, pbc), actual, atol=2e-12, rtol=2e-12)


def test_switch_boundaries_and_errors(kernel):
    for distance in [0.25, 0.4, 1.0, 1.18, 1.90, 2.05, 2.74, 3.95]:
        z = [1, 6]
        x = np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
        e, f = h.features(z, x, 0)
        assert np.allclose(native(kernel, z, x)[0], f)
        derivative = (h.radial(distance + 1e-6)[0] - h.radial(distance - 1e-6)[0]) / 2e-6
        assert np.allclose(f[0, :25], derivative, atol=5e-9)
        assert not e[25:].any() and not f[:, 25:].any()
    with pytest.raises(ValueError, match="Coincident"):
        h.features([6, 1], np.zeros((2, 3)), 1)
    for bad in [[6, 8], [0, 1], [6, 1]]:
        with pytest.raises(ValueError):
            native(kernel, bad, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="hydrogen index"):
        h.features([6, 1], x, 0)
    assert native(kernel, [6, 6], x).shape == (0, 3, h.WIDTH)


def test_equations_match_the_augmented_weighted_least_squares(kernel):
    f = importlib.import_module("hydrogen_fit")
    rng = np.random.default_rng(991)
    x = rng.normal(size=(68, 3, 12))
    y = rng.normal(size=(68, 3))
    y[0] *= 1e5
    a = f.gram(f.stats(x, y, 5.0))
    partial = sum(
        f.gram(f.stats(i, j, 5.0))
        for i, j in zip(np.array_split(x, 4), np.array_split(y, 4), strict=True)
    )
    assert np.allclose(a, partial)
    cfg, summary = f.estimate((a, 68), (a, 68), 9, [0.03])
    w = np.sqrt(1 / (1 + (np.linalg.norm(y, axis=1) / 5.0) ** 2))
    z = x[:, :, :9].reshape(-1, 9) * w.repeat(3)[:, None]
    penalty = np.diag(np.sqrt(0.03 * np.maximum(68, (z * z).sum(0))))
    coef = np.linalg.lstsq(
        np.vstack([z, penalty]), np.r_[y.ravel() * w.repeat(3), [0] * 9], rcond=None
    )[0]
    assert np.allclose(cfg["coefficients"], np.r_[coef, [0] * 3])
    assert summary[0]["validation"] == pytest.approx(
        np.square(z @ coef - y.ravel() * w.repeat(3)).sum() / 68
    )
    assert cfg["sites"] == 68 and cfg["penalty"] == 0.03


def test_score_includes_no_prediction_and_barely_zero_force(kernel):
    from collections import defaultdict

    s = importlib.import_module("hydrogen_evaluate")
    y = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.15, 0.2, 0.0], [0.0, 0.3, 0.4]])
    pred = np.stack([y, -y, np.zeros_like(y)], axis=1)
    pred[3, 0] = 0
    total = defaultdict(int)
    s.accumulate(total, y, pred, 5)
    metrics = s.finish(total, ["angular", "pair", "zero"])
    assert metrics["sites"] == 4 and metrics["directions"] == 2
    assert metrics["arms"]["angular"]["cosine"] == pytest.approx(0.5)
    assert metrics["arms"]["angular"]["mean_error"] == pytest.approx(0.125)
    assert metrics["arms"]["pair"]["cosine"] == pytest.approx(-1.0)
    assert metrics["arms"]["zero"]["component_mae"] == pytest.approx(1.1 / 12)
