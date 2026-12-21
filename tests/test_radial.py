"""Check the shifting neighbor list, dissipation and artificial fixed-shaft limit."""

import math

import numpy as np
import pytest
from test_torque import pair

from nanollm.cli import parser
from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY
from nanollm.gears.tandem import Mount
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN
from nanollm.transmission import radial

native = pytest.mark.skipif(
    not radial.LIBRARY.exists() or not LIBRARY.exists(), reason="Build the radial kernel"
)


def params(span=7.8):
    return [
        span,
        0.2,
        1.01,
        math.pi / 4,
        math.pi / 8,
        math.pi,
        0.002,
        0,
        0.08,
        0.006,
        15,
        0.999,
        0.22,
        0.25,
        0.993,
        1.5,
    ]


@native
@pytest.mark.parametrize("distance", [5.4, 6.75, 7.8, 8.4])
@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_contacts_every_step(distance, sign):
    p = params(distance)
    p[8] *= sign
    x = radial.integrate(pair(), p, 1150)
    y = radial.integrate(pair(), p, 1150, direct=True)
    np.testing.assert_allclose(x, y, rtol=2e-10, atol=1e-10)
    if distance < 6:
        assert len(x) == 1 and x[0, 14] < 0.62
    else:
        assert np.ptp(x[:, 4]) > 1e-4
        assert x[-1, 7] > 0
        assert np.all(np.diff(x[:, 6:8], axis=0) >= 0)


@native
def test_radial_derivative_work_and_heat():
    mesh = pair()
    p = params(6.75)
    trace = radial.integrate(mesh, p, 180)
    assert len(trace) == 181
    t, a, b, v, x, u, work, heat, e, fx, fy, fz, ta, tb, gap, error = trace.T
    positions = np.column_stack([a, b, p[0] + x, np.full_like(x, p[1])])
    dx = np.array([0, 0, 1e-6, 0])
    e1 = mesh.contacts(positions + dx, scale=p[2])[:, 0]
    e2 = mesh.contacts(positions - dx, scale=p[2])[:, 0]
    np.testing.assert_allclose(fx, (e2 - e1) / 2e-6, atol=1e-9, rtol=1e-7)
    dt = p[9]
    middle = u[:-1] + dt * (fx[:-1] - p[13] * x[:-1]) / (2 * p[12])
    np.testing.assert_allclose(
        np.diff(heat), 0.5 * p[12] * middle**2 * (1 - p[14] ** 2), atol=1e-14
    )
    np.testing.assert_allclose(np.diff(x), 0.5 * dt * middle * (1 + p[14]), atol=1e-14)
    cfg = dict(
        spring_ev_a2=p[13],
        damping_ev_ps_a2=-p[12] * math.log(p[14]) / dt,
        mass_ev_ps2_a2=p[12],
        inertia_ev_ps2=p[10],
        dt_ps=dt,
        stroke_angstrom=p[15],
        requested_steps=180,
        rate_rad_ps=p[8],
        ratio=mesh.ratio,
        request=dict(support_nn=8.0),
    )
    data = radial.metrics(trace, cfg)
    assert data["mount_heat_ev"] > 0
    assert data["energy_error_fraction"] < 1e-4
    assert data["peak_driver_nn"] == pytest.approx(
        np.sqrt(fx**2 + fy**2 + fz**2).max() * EV_PER_ANGSTROM_TO_NN
    )
    bad = trace.copy()
    bad[-1, 7] = -1.0
    with pytest.raises(ValueError, match="energy"):
        radial.metrics(bad, cfg)


@native
@pytest.mark.parametrize("cold", [True, False])
def test_locked_agrees_with_original_pair(cold, monkeypatch):
    mesh = pair()
    mount = Mount(7.6, 0.2, 0)
    task = duty.Duty((-250.0,), 32, dt_ps=0.02)
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    a, trace = radial.run(mesh, mount, task, stiffness=None, cold=cold, pitches=1, record=True)
    original = dynamics.drive(
        mesh, 7.6, 0.2, 0, -250.0, pitch_ps=32, dt=0.02, pitches=1, cold=cold, phase=0.01, fast=True
    )
    np.testing.assert_allclose(
        trace[:, [0, 1, 2, 3, 15, 8, 13, 14]],
        original.trace[:, [0, 1, 2, 3, 4, 5, 7, 8]],
        atol=1e-11,
    )
    assert a["status"] == original.metrics["status"]
    for k in (
        "net_work_ev",
        "positive_work_ev",
        "load_work_ev",
        "energy_error_fraction",
        "peak_reaction_nn",
    ):
        assert a[k] == pytest.approx(original.metrics[k], abs=1e-11)
    assert a["mount_heat_ev"] == a["max_travel_angstrom"] == a["min_travel_angstrom"] == 0


@native
def test_travel_limit_and_damping_control():
    p = params(6.9)
    p[14] = 1.0
    p[15] = 0.002
    trace = radial.integrate(pair(), p, 400)
    assert trace[-1, 7] == 0 and abs(trace[-1, 4]) > p[15]
    assert abs(trace[-2, 4]) <= p[15]
    assert trace[-1, 4] > 0


def test_input_contract(monkeypatch):
    q = duty.Duty((900,), 40)
    m = Mount(7.5, 0.2, 0)
    for bad in (dict(zeta=-0.1), dict(stiffness=0), dict(stiffness=float("inf")), dict(cold="no")):
        with pytest.raises(ValueError):
            radial.run(pair(), m, q, **bad)

    def fail(*args):
        raise ValueError("No initial collision-free mesh")

    monkeypatch.setattr(dynamics, "initialize", fail)
    result, trace = radial.run(pair(), m, q)
    assert trace is None and result["status"] == "unseated" and not result["admissible"]
    a = parser().parse_args(["radial", "pair", "--locked", "--cold"])
    assert a.locked and a.cold


@native
def test_switching_region_preserves_original_rounding(monkeypatch):
    """Even a one-bit torque difference can grow in a long colliding run."""
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    mesh = pair()
    _, trace = radial.run(
        mesh,
        Mount(11.7, 0.2, 0),
        duty.Duty((-250.0,), 32, dt_ps=0.02),
        stiffness=None,
        pitches=1,
        record=True,
    )
    original = dynamics.drive(
        mesh, 11.7, 0.2, 0, -250.0, pitch_ps=32, dt=0.02, pitches=1, phase=0.01, fast=True
    )
    assert np.count_nonzero(trace[:, 13]) > 100
    np.testing.assert_array_equal(trace[:, 13], original.trace[:, 7])
