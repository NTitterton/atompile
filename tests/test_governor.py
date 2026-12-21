"""Check sampling times, independent mechanics and the cost of changing torque."""

import math
from dataclasses import asdict

import numpy as np
import pytest
from test_torque import pair, params

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY
from nanollm.gears.tandem import Mount
from nanollm.transmission import coupled
from nanollm.transmission import governor as gv

native = pytest.mark.skipif(
    not all(p.is_file() for p in (LIBRARY, coupled.LIBRARY, gv.LIBRARY)),
    reason="Build transmission kernels",
)


def test_limiter_time_and_profile_checks():
    with pytest.raises(ValueError):
        gv.Governor(0.1, -0.5, 0.0)
    with pytest.raises(ValueError):
        gv.Governor(True, 0.0, 0.0)
    c = gv.Governor(1, 3, 4)
    assert c.stride(0.0025, 1600) == 400
    for dt in (0.03, 0.4, 2.0, 0.25):
        with pytest.raises(ValueError):
            c.stride(dt, 11)
    assert c.read(1.0, 1.0, 1.4) == 1.4 and c.read(0.0, 0.0, 1.4) == 1.5
    assert c.read(1.0, 0.0, 1.4) == 0
    assert c.read(1.1, 1.2, 1.0) == pytest.approx(1.1)
    for q in ([0.0, np.nan], [1.0, 1.501], [-0.1], [], [[1.0]]):
        with pytest.raises(ValueError):
            gv.playback(q)


def direct(mesh, p, n, stride, profile=None):
    # Independent half-kick integration using direct contacts, without the native neighbor list.
    span, axial, scale, pa, pb, b0, phase, dt, ia, ib, drag, base, wa, wb, mass, k, damp, _ = p[:18]
    rate, ideal, bias, speed, rel = p[18:]
    pos = np.array([0.0, b0 + pb * phase, 0.0])
    vel = np.array([wa, wb, 0.0])
    inertia = np.array([ia, ib, mass])
    decay = np.array([1.0, drag, damp])
    heat = np.zeros(3)

    def measure():
        a, b, x = pos
        energy, fx, fy, fz, ta, tb, _, gap = mesh.contacts([a, b, span + x, axial], scale=scale)
        return np.array([ta, tb, fx - k * x]), [energy, fx, fy, fz, ta, tb, gap]

    force, read = measure()
    rows = []
    for i in range(n + 1):
        a, b, x = pos
        wa, wb, v = vel
        if i == n:
            g = 0.0
        elif not i % stride:
            u = wa / rate
            g = (
                profile[i // stride % len(profile)]
                if profile is not None
                else min(1.5, max(0.0, bias + speed * (1 - u) + rel * (wb / ideal - u)))
            )
        rows.append(
            [i * dt, a, b, wa, wb, heat[1], *read, a / pa + (b - b0) / pb, x, v, heat[2], g]
        )
        if i < n:
            motor = np.array([base * g / bias, 0.0, 0.0])
            mid = vel + 0.5 * dt * (force + motor) / inertia
            vel = mid * decay
            heat += 0.5 * inertia * (mid * mid - vel * vel)
            pos += 0.5 * dt * (mid + vel)
            force, read = measure()
            vel += 0.5 * dt * (force + motor) / inertia
    return np.array(rows)


@native
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("profile", [None, [1.3, 0.4, 0.75, 1.5, 0.0]])
def test_variable_torque_direct_and_energy(sign, profile):
    p = params(6.75) + [0.22, 0.25, 0.993, 1.5]
    p[11:14] = [x * sign for x in p[11:14]]
    p.extend([p[12], p[13], 1.3, 0.2, 0.7])
    n, stride = 180, 6
    data = gv.integrate(pair(), p, n, stride, profile)
    expected = direct(pair(), p, n, stride, profile)
    np.testing.assert_allclose(data, expected, rtol=2e-10, atol=1e-10)
    assert np.ptp(data[:-1, -1]) > 0.01
    config = dict(
        requested_steps=n,
        dt_ps=p[7],
        target_driver_rad_ps=p[12],
        ratio=0.5,
        stroke_angstrom=p[17],
        driver_inertia_ev_ps2=p[8],
        follower_inertia_ev_ps2=p[9],
        mass_ev_ps2_a2=p[14],
        spring_ev_a2=p[15],
        damping_ev_ps_a2=-p[14] * math.log(p[16]) / p[7],
        bias_torque_pn_nm=p[11] * gv.EV_TO_PN_NM,
        ideal_work_ev=p[11] * p[12] * data[-1, 0],
        request=dict(support_nn=8.0),
        controller=asdict(gv.Governor(stride * p[7], 0.2, 0.7)),
        profile_sha256=gv.signature(profile) if profile else None,
        gain=p[20],
    )
    rec = gv.metrics(data, config, profile)
    assert rec["energy_error_fraction"] < 1e-4
    assert rec["readings"] == 30 and rec["peak_motor_pn_nm"] <= 1.5 * gv.EV_TO_PN_NM + 1e-8
    expected_work = np.diff(expected[:, 1]) * expected[:-1, -1] * sign
    assert rec["net_work_ev"] == pytest.approx(math.fsum(expected_work), abs=1e-12)
    assert rec["positive_work_ev"] == pytest.approx(math.fsum(max(0.0, x) for x in expected_work))
    assert rec["delivery_fraction"] == pytest.approx(
        rec["load_work_ev"] / (rec["positive_work_ev"] + max(0, -rec["delta_energy_ev"]))
    )
    replay = gv.integrate(pair(), p, n, stride, data[:-1:stride, -1])
    np.testing.assert_array_equal(replay, data)
    bad = data.copy()
    bad[3, -1] += 0.01
    with pytest.raises(ValueError):
        gv.metrics(bad, config, profile)
    bad = data.copy()
    bad[:stride, -1] = 0.001
    with pytest.raises(ValueError, match="observation"):
        gv.metrics(bad, config, profile)
    bad = data.copy()
    bad[-1, 16] += 1.0
    assert "energy" in gv.metrics(bad, config, profile)["failures"]


@native
@pytest.mark.parametrize("cold", [False, True])
def test_constant_and_replay_agree_with_prior_simulator(monkeypatch, cold):
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    args = pair(), Mount(7.65, 0.2, 0), duty.Duty((-260.0,), 32, dt_ps=0.01)
    options = dict(stiffness=30.0, zeta=0.7, pitches=1, record=True, cold=cold, gain=1.4)
    orig, tr = coupled.run(*args, **options)
    data, r = gv.run(*args, gv.Governor(1, 0, 0), **options)
    fixed, s = gv.run(*args, gv.Governor(1, 25, 6), profile=[1.4], **options)
    for rec, arr in ((data, r), (fixed, s)):
        np.testing.assert_allclose(arr[:, :-1], tr, atol=1e-12)
        for k, v in orig.items():
            if k in ("version", "torque_pn_nm"):
                continue
            assert rec[k] == (pytest.approx(v, abs=1e-12) if isinstance(v, float) else v)
    with pytest.raises(ValueError, match="divide"):
        gv.run(*args, gv.Governor(1, 1, 0), profile=[1.4] * 3, **options)
