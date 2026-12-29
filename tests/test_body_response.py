"""Analytic targets and invariants for the carbon spring screen."""

import numpy as np
import pytest

from nanollm.workshop import body_response as s


def example():
    # Three orthogonal, fixed links meet at (2,0,0). A fourth link sees
    # the y-component of the moving endpoint's rotation, equal to 2.
    x = np.array([[2.0, 0, 0], [1.0, 0, 0], [2.0, -1, 0], [2.0, 0, 1], [2.0, 1, 0]])
    first = np.array([[0, 1], [0, 2], [0, 3]])
    second = np.array([[0, 4]])
    hub = np.array([False, True, True, True, False])
    rim = np.array([False, False, False, False, True])
    return x, first, second, hub, rim


@pytest.mark.parametrize("k", [0.1, 0.25, 0.5, 1])
def test_twist_in_series(k):
    x, first, second, hub, rim = example()
    result, u = s.response(x, first, second, hub, rim, k)
    # min y^2+k(2-y)^2
    assert result["score_A2"] == pytest.approx(4 * k / (1 + k))
    assert result["first_share"] == pytest.approx(k / (1 + k))
    np.testing.assert_allclose(u[0], [0, 2 * k / (1 + k), 0], atol=1e-14)
    assert not u[hub].any()
    assert np.array_equal(u[rim], s.modes(x[rim]))
    opposite, back = s.response(x, first, second, rim, hub, k)
    assert result == opposite
    np.testing.assert_allclose(u + back, s.modes(x), atol=1e-13)


def test_frame_invariance():
    x, a, b, h, r = example()
    op = s.rigidity(x, np.vstack((a, b)))
    for axis in np.eye(3):
        assert np.max(np.abs(op @ (x * 0 + axis).ravel())) < 1.0e-14
        assert np.max(np.abs(op @ np.cross(x, axis).ravel())) < 1.0e-14
    score, y = s.response(x, a, b, h, r)
    rot = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0.0, 0.0, 1.0]])
    other, z = s.response(x @ rot + [0, 0, 10], a[::-1, ::-1], b[:, ::-1], h, r)
    assert score == other
    np.testing.assert_allclose(y @ rot, z, atol=1e-13)


def test_two_step_pairs():
    # Carbon square. Each diagonal has two paths. No path via hydrogen.
    sites, a, b = s.edges([6, 6, 1, 6, 6], [[0, 1], [1, 3], [3, 4], [4, 0], [2, 1]])
    assert sites.tolist() == [0, 1, 3, 4]
    assert a.tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]]
    assert b.tolist() == [[0, 2], [1, 3]]
    _, _, b = s.edges([6] * 3, [[0, 1], [0, 2], [2, 1]])
    assert b.shape == (0, 2)


@pytest.mark.parametrize("graph", [[[1, 2], [2, 1]], [[0, 0]], [[2, 3]], [[0, 1]], [[1, -1]]])
def test_bad_graph(graph):
    with pytest.raises(ValueError):
        s.edges([6, 6, 6], graph)


def test_degenerate():
    x, a, b, h, r = example()
    with pytest.raises(ValueError, match="Unrestrained"):
        s.response(x, a[:2], b, h, r)
    with pytest.raises(ValueError, match="Repeated"):
        s.response(x, a, a[:1, ::-1], h, r)
    with pytest.raises(ValueError, match="link array"):
        s.rigidity(x, np.array([[-1, 2]]))
    with pytest.raises(ValueError, match="Degenerate"):
        s.rigidity(x, np.array([[1, 1]]))
    with pytest.raises(ValueError, match="clamps"):
        s.response(x, a, b, h, h)
    with pytest.raises(ValueError, match="body"):
        s.response(x, a, b, ~r, r)
    for k in [0, -0.1, float("nan"), float("inf"), True, 1.1]:
        with pytest.raises(ValueError, match="weight"):
            s.response(x, a, b, h, r, k)
