"""Cross-check the interacting motor and support against the two simpler systems."""

import math

import numpy as np
import pytest
from test_torque import pair, params

from nanollm.cli import parser
from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY
from nanollm.gears.tandem import Mount
from nanollm.transmission import coupled, torque

native = pytest.mark.skipif(
    not coupled.LIBRARY.exists() or not torque.LIBRARY.exists() or not LIBRARY.exists(),
    reason="Build all gear kernels",
)


@native
@pytest.mark.parametrize("distance", [5.4, 6.75, 7.8, 8.4])
@pytest.mark.parametrize("sign", [-1, 1])
def test_three_degrees_of_freedom_direct_reference(distance, sign):
    p = params(distance) + [0.22, 0.25, 0.993, 1.5]
    p[11:14] = [x * sign for x in p[11:14]]
    actual = coupled.integrate(pair(), p, 1050)
    direct = coupled.integrate(pair(), p, 1050, direct=True)
    np.testing.assert_allclose(actual, direct, rtol=2e-10, atol=1e-10)
    if distance < 6:
        assert len(actual) == 1 and actual[0, 12] < 0.62
    else:
        assert np.ptp(actual[:, 14]) > 1e-5
        assert np.all(np.diff(actual[:, [5, 16]], axis=0) >= 0)
        assert actual[-1, 16] > 0
        assert np.ptp(actual[:, 3]) > 0


@native
@pytest.mark.parametrize("cold", [True, False])
def test_clamp_matches_the_constant_torque_integrator(cold, monkeypatch):
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    args = pair(), Mount(7.65, 0.2, 0), duty.Duty((-260.0,), 32, dt_ps=0.01)
    observed, data = coupled.run(*args, stiffness=None, cold=cold, pitches=1, record=True)
    control, fixed = torque.run(*args, cold=cold, pitches=1, record=True)
    np.testing.assert_allclose(data[:, :14], fixed, atol=1e-12)
    assert not np.any(data[:, 14:])
    for key, value in control.items():
        if key == "version":
            continue
        if isinstance(value, float):
            assert observed[key] == pytest.approx(value, rel=1e-10, abs=1e-11)
        else:
            assert observed[key] == value


@native
def test_work_and_guide_heat_are_different():
    p = params(6.75) + [0.22, 0.25, 0.993, 1.5]
    data = coupled.integrate(pair(), p, 180)
    config = dict(
        requested_steps=180,
        dt_ps=p[7],
        target_driver_rad_ps=p[12],
        ratio=0.5,
        stroke_angstrom=p[-1],
        driver_inertia_ev_ps2=p[8],
        follower_inertia_ev_ps2=p[9],
        mass_ev_ps2_a2=p[14],
        spring_ev_a2=p[15],
        damping_ev_ps_a2=-p[14] * math.log(p[16]) / p[7],
        torque_pn_nm=p[11] * coupled.EV_TO_PN_NM,
        ideal_work_ev=p[11] * p[12] * data[-1, 0],
        request=dict(support_nn=8.0),
    )
    rec = coupled.metrics(data, config)
    assert rec["status"] == "completed"
    assert rec["mount_heat_ev"] > 0 and rec["load_work_ev"] > 0
    assert rec["energy_error_fraction"] < 1e-4
    assert rec["work_vs_ideal"] == pytest.approx(data[-1, 5] / config["ideal_work_ev"])
    assert rec["net_work_ev"] == pytest.approx(p[11] * data[-1, 1])
    spring = 0.5 * p[15] * (data[-1, 14] ** 2)
    velocity = 0.5 * p[14] * (data[-1, 15] ** 2)
    assert rec["delta_spring_ev"] == pytest.approx(spring)
    assert rec["delta_translation_ev"] == pytest.approx(velocity)
    altered = data.copy()
    altered[-1, 16] += 1
    assert "energy" in coupled.metrics(altered, config)["failures"]
    altered[-1, 16] = -1
    with pytest.raises(ValueError, match="work record"):
        coupled.metrics(altered, config)
    with pytest.raises(ValueError, match="work record"):
        coupled.metrics(data[:-1], config)


def test_moving_torque_cli_and_validation(monkeypatch):
    p = parser().parse_args(["torque", "pair", "--stiffness", "100", "--zeta", "0.2", "--cold"])
    assert p.stiffness == 100 and p.zeta == 0.2 and p.cold
    assert parser().parse_args(["torque", "pair"]).stiffness is None

    def fail(*args):
        raise ValueError("No initial collision-free mesh")

    monkeypatch.setattr(dynamics, "initialize", fail)
    args = pair(), Mount(7.0, 0, 0), duty.Duty((750,), 30)
    r, trace = coupled.run(*args, record=True)
    assert r["status"] == "unseated" and trace is None and r["credit"] == 0
    for kwargs in [
        dict(zeta=-1),
        dict(stiffness=0),
        dict(stiffness=float("inf")),
        dict(gain=True),
        dict(pitches=-1),
    ]:
        with pytest.raises(ValueError):
            coupled.run(*args, **kwargs)
