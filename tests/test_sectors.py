"""Resolve a toy problem independently and verify a change of coordinates on H16."""

import numpy as np
import pytest

from nanollm.workshop import body_cuts as cuts
from nanollm.workshop import body_response as spring
from nanollm.workshop import sectors as s


def test_bins():
    origin = np.zeros((8, 3))
    x = np.array([1, -1, 1, -1, 1, -1, 0, 0])
    y = np.array([0, 0, 1, 1, -1, -1, 1, -1])
    origin[:, 0] = x
    origin[:, 1] = y
    assert s.sectors(origin).tolist() == [0, 4, 1, 3, 7, 5, 2, 6]
    assert s.sectors(origin, 1).tolist() == [7, 3, 0, 2, 6, 4, 1, 5]
    with pytest.raises(ValueError):
        s.sectors(origin, True)
    with pytest.raises(ValueError):
        s.sectors(np.array([[np.nan, 1, 0]]))
    with pytest.raises(ValueError, match="No rim"):
        s.loads(origin)
    with pytest.raises(ValueError, match="Empty"):
        s.loads(origin[:2] * 41)


def test_point_load_and_stiffness():
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 5.0],
            [5.0, -1.0, 1.0],
            [41.0, 2.0, 3.0],
            [0.0, 42.0, -2.0],
        ]
    )
    i = np.array([[0, 4], [1, 4], [2, 4], [1, 5], [2, 5], [3, 5], [4, 5]])
    j = np.array([[0, 5], [3, 4]])
    rng = np.random.default_rng(334)
    forces = np.zeros((len(x), 3, 5))
    forces[4:] = rng.normal(size=(2, 3, 5)) * 0.004
    # Independent dense Hessian by accumulating 3x3 blocks.
    h = np.zeros((6, 6))
    for edges, weight in [(i, 1.0), (j, 0.25)]:
        for p, q in edges:
            diff = x[p] - x[q]
            t = np.outer(diff, diff) * weight / diff.dot(diff)
            for a, sign in ((p, 1), (q, -1)):
                if a < 4:
                    continue
                for b, sg in ((p, 1), (q, -1)):
                    if b < 4:
                        continue
                    m, n = (a - 4) * 3, (b - 4) * 3
                    h[m : m + 3, n : n + 3] += sign * sg * t
    f = forces[4:].reshape(6, -1)
    target = 1 / np.sum(f * np.linalg.solve(h, f), axis=0)
    k, checks = s.equilibrium(x, i, j, forces)
    assert k == pytest.approx(target, rel=1e-11)
    for name, e in checks.items():
        if name != "min_pivot":
            assert e < 1e-11
    with pytest.raises(ValueError, match="hub"):
        s.equilibrium(x, i, j, forces + 1.0)
    with pytest.raises(ValueError, match="Unrestrained"):
        s.equilibrium(x, i[:1], j, forces)
    with pytest.raises(ValueError):
        s.equilibrium(x, i, j, forces * 0)


def test_reference_turn():
    part = cuts.stock()[1].base
    sites, i, j = spring.edges(part.atoms.numbers, part.bonds)
    x = part.atoms.xyz[sites]
    data = s.measure(part)
    assert len(data["stiffness_A2"]) == len(data["rim"]) == 16
    assert sum(data["rim"][:8]) == sum(data["rim"][8:]) == np.sum(cuts.radii(x) >= 40)
    assert np.array(data["stiffness_A2"]).min() > 0
    counts, f = s.loads(x)
    assert counts == data["rim"]
    assert np.min(np.linalg.norm(f.sum(0), axis=0)) > 0
    assert f[cuts.radii(x) < 40].sum() == 0.0
    assert np.all(f[cuts.radii(x) < 40] == 0)
    z = np.column_stack((-x[:, 1], x[:, 0], x[:, 2]))
    n, v = s.loads(z)
    u, checks = s.equilibrium(z, i, j, v)
    assert n == np.roll(np.reshape(counts, (2, 8)), 2, axis=1).ravel().tolist()
    assert u == pytest.approx(
        np.roll(np.reshape(data["stiffness_A2"], (2, 8)), 2, axis=1).ravel(), rel=1e-9
    )
    compact = s.measure(part, False)
    assert compact["stiffness_A2"] == pytest.approx(data["stiffness_A2"][:8], rel=1e-10)


def test_invalid_target():
    x = np.zeros((6, 3))
    targets = np.full((6, 3, 3), np.nan)
    with pytest.raises(ValueError, match="inputs"):
        s.equilibrium(x, None, None, targets)
