"""Energy accounting along the line between two computed Cartesian states."""

from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.bevel import work


def test_exact_and_inexact_trapezoids():
    # F(x)=x^2. Simpson integrates the work exactly at every even size.
    x = np.linspace(0.0, 1.0, 17)
    values = np.stack((x**2, x, -2 * x**2), axis=1)
    drop = np.array([1 / 3, 0.5, -2 / 3])
    data = work.quadrature(values, drop, [1, 2, 4, 8, 16])
    for row in data:
        n = row["intervals"]
        assert np.allclose(row["trapezoid_error_ev"], np.array([-1, 0, 2]) / (6 * n * n))
        if n > 1:
            assert np.allclose(row["simpson_error_ev"], 0)
    with pytest.raises(ValueError):
        work.quadrature(values, drop, [1, 3])


def fixture():
    sys = SimpleNamespace(dt=0.2, mass=np.array([1.0, 2.0]), fixed=np.array([False, True]))
    old = work.Position(
        np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 2, 3)), np.array([0.0, 0.0]), np.zeros(21)
    )
    old.force[:, 0, 0] = [2.0, 4.0]
    old.force[:, 1, 0] = 100  # stationary anchor
    vhalf = 0.5 * sys.dt * 3
    dx = vhalf * sys.dt
    speed = vhalf + 0.5 * sys.dt * 5
    x, v = np.zeros((2, 3)), np.zeros((2, 3))
    x[0, 0], v[0, 0] = dx, speed
    force = np.zeros_like(old.force)
    force[:, 0, 0] = [4.0, 6.0]
    row = np.zeros(21)
    drop = np.array([3 * dx + 0.06, 5 * dx - 0.01])
    row[6] = speed**2 / 2
    row[11] = drop.mean() - row[6]
    return sys, old, work.Position(x, v, force, -drop, row)


def test_residual_excludes_the_held_atom():
    system, p, q = fixture()
    d = work.step(system, p, q)
    assert d["member_defect_ev"] == pytest.approx([0.06, -0.01])
    assert d["free_kick_ev"] == pytest.approx((3**2 - 5**2) * system.dt**2 / 8)
    assert d["kinetic_ev"] == pytest.approx(d["free_kick_ev"])
    assert d["constrained_ev"] == pytest.approx(0)
    s = work.summary([d])
    assert s["residual_ev"] == pytest.approx(q.row[11])
    assert s["residual_ev"] == pytest.approx(s["potential_ev"] + s["kinetic_ev"])


def test_changed_residual_or_velocity_is_detected():
    system, p, q = fixture()
    q.row[11] += 1
    with pytest.raises(ValueError, match="residual"):
        work.step(system, p, q)
    q.row[11] -= 1
    q.v[0, 1] = 0.01
    with pytest.raises(ValueError, match="kicks"):
        work.step(system, p, q)


def test_plan_uses_a_specific_earlier_trace(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_work

    assert bevel_work.source().step_fs == 0.1
    assert max(bevel_work.plan()["steps"]) == 100
    assert len(bevel_work.plan()["chain"]) == 64
