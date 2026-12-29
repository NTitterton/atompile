"""Calibration, reproducible state layout and independent shaft checks."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import loaded_pair as p


def test_angular_energy_check():
    axis = np.array([20.0, 0.0, 0.0])
    fixture = SimpleNamespace(n=2, axis=axis)
    x = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [22.0, 0.0, 0.0], [20.0, 3.0, 0.0]])
    f = np.array([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    got = p.energy_derivatives(lambda y: (-float(np.sum(y * f)), f), fixture, x)
    for record, want in zip(got, (4.0, 1.0), strict=True):
        expected = want * p.check.EV_TO_PN_NM
        assert record["extrapolated_pN_nm"] == pytest.approx(expected, abs=1e-7)
        assert record["differences_pN_nm"] == pytest.approx([expected] * 2, abs=1e-5)


def test_raw_bytes():
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    f = -x
    raw = p.encode(x, f)
    assert len(raw) == 96
    assert np.frombuffer(raw, dtype="<f8").tolist() == [1, 2, 3, -1, -2, -3, 4, 5, 6, -4, -5, -6]
    f[0, 0] = math.nan
    with pytest.raises(ValueError, match="Invalid"):
        p.encode(x, f)


def test_no_seat_is_preserved():
    rigid = dict(reason="no bracket")
    row, raw = p.measure(None, None, p.CONTROL, 0.5, -1, rigid)
    assert row["rigid"] == rigid and row["state"] is raw is None
    assert row["stop"] == "no rigid seat"
    assert p.audit(None, None, row, None) == {"stop": "no rigid seat"}
    with pytest.raises(ValueError, match="Unexpected"):
        p.audit(None, None, row, b"")
    with pytest.raises(ValueError, match="drawing"):
        p.gears("9" * 16)


@pytest.mark.parametrize("turn,sign", [(16, 1), (-0.1, -1), (0, 0), (0, True), (math.nan, -1)])
def test_wrong_start(turn, sign):
    with pytest.raises(ValueError):
        p.seat(p.CONTROL, turn, sign)
