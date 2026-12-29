"""The metric can change the path but must not add elastic energy."""

from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import sector_metric as m


def tetra():
    x = np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    return SimpleNamespace(
        z=np.array([6, 1, 1, 1, 1]),
        x=x,
        hub=np.array([True] + [False] * 4),
        bonds=np.array([[1, 0], [0, 2], [3, 0], [4, 0]]),
    )


def test_metric():
    x = tetra()
    shell = m.shell(x.z, x.bonds)
    other = [(i, j) for i in range(1, 5) for j in range(i + 1, 5)]
    assert shell.tolist() == list(map(list, other))
    rng = np.random.default_rng(93)
    d = rng.normal(size=x.x.shape)
    d[x.hub] = 0

    def along(links):
        value = 0.0
        for i, j in links:
            dx = x.x[i] - x.x[j]
            q = d[i] - d[j]
            value += (dx @ q) ** 2 / (dx @ dx)
        return value

    u = d[1:].ravel()
    mat = m.matrix(x)
    assert u @ (mat @ u) == pytest.approx(28 * along(x.bonds) + 4 * along(other) + 0.1202 * (u @ u))
    assert np.linalg.eigvalsh(mat.toarray())[0] > 0
    transform = m.metric(x)
    np.testing.assert_allclose(transform.pull(mat @ transform.step(u)), u, atol=1e-9)
    v = rng.normal(size=u.shape)
    assert transform.pull(v) @ u == pytest.approx(v @ transform.step(u))


def test_bad_graph():
    x = tetra()
    for edges in (
        x.bonds[:-1],
        x.bonds[[0, 1, 1, 2]],
        np.array([[1, 1]]),
        np.array([[1, 9]]),
        x.bonds.astype(float),
    ):
        with pytest.raises(ValueError):
            m.shell(x.z, edges)
