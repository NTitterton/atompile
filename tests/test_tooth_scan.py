"""Full-assembly checks including signed bisection and storage errors."""

from dataclasses import astuple
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import tooth_scan as s


class Sample:
    follower = SimpleNamespace(period=np.pi / 8)

    def __init__(self, sign):
        self.load = s.t.torque(sign) / s.t.TORQUE

    def poses(self, x, y, *_):
        return np.stack(np.broadcast_arrays(x, y - 5), axis=-1)

    def contacts(self, where):
        turn, lag = where[..., 0], where[..., 1]
        error = lag - 0.0123456 * turn
        v = np.zeros((*turn.shape, 8))
        v[..., 0] = lag * self.load * self.follower.period + 5 * error**2
        v[..., 4] = -self.load / 2 + error
        v[..., 5] = -self.load - 10 * error / self.follower.period
        v[..., 6:] = 1
        return v


@pytest.mark.parametrize("sign", [-1, 1])
def test_direct_zero(sign):
    mesh = Sample(sign)
    angles = np.array([0.1, 0.9, -2.0, 1.77, 100.0])
    lag = s.t.lag_grid(True)
    field = mesh.contacts(s.t.coordinates(mesh, angles[:, None], lag))
    out = s.finish(mesh, angles, lag, field, sign)
    assert out[-1].reason == "endpoint"
    for i, pt in enumerate(out[:-1]):
        assert pt.lag == pytest.approx(0.0123456 * angles[i], abs=1e-12)
        assert pt.ticks == 0 and abs(pt.imbalance_pN_nm) < 1e-7


def pair():
    return [
        list(astuple(s.t.Point(None, 0.12, sign * 462.501, sign, 0.89, 4.5, 0.0)))
        for sign in (1, -1)
    ]


def test_both_loads():
    content = [pair() for i in range(256)]
    info = s.metrics(content, 16)
    assert info["misses"] == 0 and info["squared_ticks"] == 512
    assert info["rms_pN_nm"] == 0.001
    content[0][0] = list(astuple(s.t.Point("unstable")))
    content[0][1] = list(astuple(s.t.Point("support", -0.2, -462.5, 0, 1.25, 8.1, 0)))
    info = s.metrics(content, 16)
    assert info["misses"] == 2 and info["squared_ticks"] == 510
    content[1].reverse()
    with pytest.raises(ValueError):
        s.metrics(content, 16)


@pytest.mark.parametrize(
    "i,v", [(0, "missing"), (1, 0.36), (2, 500), (3, True), (4, 0.55), (5, -3), (6, 0.1)]
)
def test_bad_point(i, v):
    rows = [pair() for _ in range(256)]
    rows[0][0][i] = v
    with pytest.raises(ValueError):
        s.validate(rows, 16)


def test_diff():
    a = [{"teeth": [], "ticks": [[1], [0]]}]
    assert s.compare([pair()], a, "0" * 16) == [[0, -1, 0, -1]]
    assert s.compare([pair()], a, s.p.ORIGINAL) is None
    with pytest.raises(ValueError):
        s.compare([], a, "0" * 16)


def test_no_silent_replacement(tmp_path):
    data = tmp_path / "reading"
    with pytest.raises(ValueError):
        s.write_once(data, b"v", True)
    s.write_once(data, b"v", False)
    s.write_once(data, b"v", True)
    for mode in [True, False]:
        with pytest.raises(ValueError):
            s.write_once(data, b"new", mode)
    with pytest.raises(ValueError):
        s.file(tmp_path, "../README", 16)
    with pytest.raises(ValueError):
        s.file(tmp_path, "1" * 16, 32)


def test_all_controls_are_registered():
    plan = s.p.restore(s.PICK)
    assert len(s.jobs(plan)) == 42
    assert len(set(plan["motion"].values())) == 10
    assert plan["best"]["16"]["name"] == "3010100233132320"
    assert plan["best"]["1"]["squared_ticks"] == 16164863139394


@pytest.mark.skipif(not s.t.parts.LIBRARY.exists(), reason="Build contact kernel")
def test_reassemble_every_contact_column():
    mesh = s.p.assembly("0123" * 4)[0]
    pieces = s.t.split_mesh(s.p.partition())
    lags = np.linspace(-0.35, 0.35, 23)
    for turn in [0.15, 4.0, 7.55, 12, 15.95]:
        base, patches = s.t.components(pieces, turn, lags)
        combined = s.t.combine(base, patches, [[i % 4 for i in patches]])[0]
        direct = mesh.contacts(s.t.coordinates(mesh, turn, lags))
        np.testing.assert_allclose(direct, combined, rtol=1e-10, atol=1e-8)
