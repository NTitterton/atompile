"""Exercise all contact subsets on synthetic compliance matrices."""

import numpy as np
import pytest

from atompile import shared_load as m


def fields():
    q = (np.arange(8) + 0.42) * np.pi / 4
    x = np.zeros((10, 3))
    x[:8, :2] = 45 * np.column_stack((np.cos(q), np.sin(q)))
    x[9, :2] = [2, 1]
    z = np.full(len(x), 6)
    return z, x, m.unit(z, x)


def test_translation_rotation_and_local_residual():
    _, x, w = fields()
    delta = np.cross([0.0, 0.0, 0.002], x) + [0.01, 0.02, 0.03]
    val = m.motion(w, x, delta, 3)
    assert val["rotation_mdeg"] == pytest.approx(m.CONVERT * 0.002)
    assert val["center_translation_A"] == pytest.approx([0.01, 0.02])
    assert val["projection_mdeg"]["residual"] == pytest.approx(0.0, abs=1e-9)
    shift = np.zeros_like(x)
    shift[1, :2] = [0.3, 0.2]
    y = m.motion(w, x, shift, 1)
    assert sum(y["projection_mdeg"].values()) == pytest.approx(y["readings_mdeg"][1])
    assert y["rms_residual_A"] > 0 and abs(y["projection_mdeg"]["residual"]) > 0
    with pytest.raises(ValueError):
        m.motion(w, x, delta * float("nan"), 3)


def test_equal_compliance_and_opposite_reaction():
    _, _, w = fields()
    f = w.sum(axis=1) * 10000
    c = np.eye(8) * 200
    result = m.solutions(c, f)
    assert result == m.solutions(c, f, True)
    for i in range(1, 9):
        x = result["unconstrained"][str(i)]
        assert x["active"] == list(range(i))
        assert x["deflection_mdeg"] == pytest.approx(200 / i)
    b = result["balanced"]
    assert b["1"] is None
    assert b["2"]["active"] == [0, 4]
    assert b["2"]["deflection_mdeg"] == pytest.approx(100)
    assert b["8"]["shares"] == [m.COUNT // 8] * 8
    assert result["layouts"]["four"]["magnitude_pN"] < 1e-9
    with pytest.raises(ValueError):
        m.allocate(-c, f, True)
    with pytest.raises(ValueError):
        m.allocate(c, np.ones((8, 3)), False)


def test_interior_and_boundary():
    c = np.diag(np.arange(1.0, 9.0))
    f = np.zeros((8, 3))
    out = m.allocate(c, f, False)["8"]
    expect = 1 / np.arange(1.0, 9.0)
    assert m.weights(out["shares"]) == pytest.approx(expect / expect.sum(), abs=1e-9)
    c[:2, :2] = [[1.0, 1.2], [1.2, 2.0]]
    out = m.allocate(c, f, False)["8"]
    assert 1 not in out["active"] and 0 in out["active"]
    assert c[1] @ m.weights(out["shares"]) > out["deflection_mdeg"]
    for bad in ([12] * 8, [m.COUNT, 0, 0, 0, 0, 0, 1, -1], [m.COUNT, False, 0, 0, 0, 0, 0, 0]):
        with pytest.raises(ValueError):
            m.weights(bad)
    with pytest.raises(ValueError):
        m.fractions(np.ones(8))
    assert m.fractions([1 / 3] * 3 + [0] * 5) == [333333334, 333333333, 333333333] + [0] * 5


def test_synthetic_response():
    z, x, w = fields()
    changes = {}
    for j in range(8):
        for load in m.rim_arcs.LOADS:
            dy = w[j] * load / 80
            changes[f"{j}.{load}"] = (np.sum(w[j] * dy), x + dy)
    data = m.assemble(z, x, x, changes)
    expected = m.CONVERT * (1000 / 80) / 45**2
    assert data["small"]["matrix_mdeg"][3][3] == pytest.approx(expected)
    assert data["layouts"]["uniform"]["deflection_mdeg"] == pytest.approx(expected / 8)
    assert data["maximum_amplitude_gap_mdeg"] < 1e-8
    assert m.assemble(z, x, x, changes, True) == data
    changes["2.500"] = (1.2, x)
    with pytest.raises(ValueError):
        m.assemble(z, x, x, changes)
    changes.pop("2.500")
    with pytest.raises(ValueError):
        m.assemble(z, x, x, changes)
