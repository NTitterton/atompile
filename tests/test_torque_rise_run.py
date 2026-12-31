"""Compare scheduled torque against angular momentum, direct contacts and prior launches."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_torque import pair, params

from scripts.workshop import torque_rise as testbed

r, solve = testbed.api, testbed.solver
native = pytest.mark.skipif(
    not (solve.governor.LIBRARY.is_file() and solve.torque.LIBRARY.is_file()),
    reason="Build the two kernels",
)


def source(sign):
    return dict(
        gain=1.0,
        ratio=0.5,
        cold=True,
        clock=5,
        dt_ps=0.005,
        requested_steps=134400,
        initial_phase_teeth=0.002,
        span_angstrom=40.0,
        axial_angstrom=0.2,
        torque_pn_nm=535 * sign,
        driver_inertia_ev_ps2=8000.0,
        follower_inertia_ev_ps2=14000.0,
        target_driver_rad_ps=sign * math.pi / (8 * 42) * 2,
        drag_ev_ps=abs(1070 / r.EV * 8 * 42 / math.pi),
        request=dict(scale=1.0, loads=[1070 * sign], support_nn=8),
        ideal_work_ev=1070 * math.tau / r.EV,
    )


@native
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("name", ["rise21", "rise42", "rise84", "wait21"])
def test_isolated_driver_angular_impulse(sign, name):
    initial = source(sign)
    x = solve.drive(pair(), initial, name)
    q = solve.record(x, name, initial)
    result = r.check(name, initial, q)
    assert result["status"] == "slipped" and not result["ok"]
    # The follower is out of range. Only motor impulses change the driver.
    assert np.all(x[:, 6:12] == 0)
    assert np.all(x[:, 4] == 0)
    expected = sign * q["impulse_pN_nm_ps"] / r.EV
    assert x[-1, 3] * 8000 == pytest.approx(expected, abs=1e-8)
    energy = 8000 * x[-1, 3] ** 2 / 2
    assert q["result"]["positive_work_ev"] == pytest.approx(energy, abs=1e-10)
    assert q["result"]["net_work_ev"] == pytest.approx(energy, abs=1e-10)
    assert q["result"]["elapsed_ps"] < 672
    bad = deepcopy(q)
    bad["result"]["admissible"] = True
    with pytest.raises(ValueError):
        r.check(name, initial, bad)
    bad = deepcopy(q)
    bad["travel"][-1][1] += 0.01
    with pytest.raises(ValueError):
        r.check(name, initial, bad)
    bad = deepcopy(q)
    bad["end"]["driver_rad_ps"] += 0.1
    with pytest.raises(ValueError):
        r.check(name, initial, bad)
    bad = deepcopy(q)
    bad["peak"]["time_ps"] += 0.001
    with pytest.raises(ValueError):
        r.check(name, initial, bad)
    with pytest.raises(ValueError):
        r.check("step", initial, q)


@native
@pytest.mark.parametrize("sign", [-1, 1])
def test_rigid_contact_at_half_ps_boundaries(sign):
    p = params(7.75)
    p[11:] = [sign * 0.35, 0.0, 0.0]
    n = 400
    m = pair()
    g = p + [1.0, 0.0, 1.0, 1.0, 0.02, -0.01, 1.0, 0.0, 0.0]
    old = solve.torque.integrate(m, p, n)
    new = solve.governor.integrate(m, g, n, 100, [1.0])
    assert np.array_equal(new[:, :14], old)
    # Independent direct contacts with an imposed change every 100 steps.
    from test_governor import direct

    q = r.sequence("rise42")[:4]
    trace = solve.governor.integrate(m, g, n, 100, q)
    assert len(trace) == 401 and np.all(trace[:, 14:17] == 0)
    # direct() also models a translating support. Remove that degree of freedom
    # with a very large mass. Motion is negligible in the direct calculation.
    g[14] = 1.0e50
    target = direct(m, g, n, 100, q)
    np.testing.assert_allclose(trace, target, rtol=2e-10, atol=1e-10)


def test_control_period_and_static_mount():
    initial = source(-1)
    a = solve.parameters(pair(), initial)
    assert len(a) == 23 and a[12:14] == [0.0, 0.0] and a[15:17] == [0.0, 1.0]
    assert a[11] == -535 / r.EV and a[6] == 0.002
    with pytest.raises(ValueError, match="timing"):
        solve.drive(pair(), dict(initial, dt_ps=0.00125), "step")
    with pytest.raises(ValueError):
        solve.parameters(pair(), dict(initial, cold=False))


def test_groups_and_order(tmp_path):
    old = testbed.seats.jobs("measure")
    assert old == testbed.seats.jobs("repeat")[::-1] and len(set(old)) == 256
    key = old[0]
    for phase in testbed.PHASES:
        file = testbed.path(tmp_path, phase, key)
        file.parent.mkdir()
        testbed.store.save(
            file,
            dict(run="fixed", phase=phase, key=key, rows=dict.fromkeys(r.PROFILES, phase)),
            testbed.LIMIT,
        )
    with pytest.raises(ValueError, match="Different repeat"):
        testbed.repeated(tmp_path, key, "fixed")
    with pytest.raises(ValueError, match="Changed launch"):
        testbed.repeated(tmp_path, key, "other")
    with pytest.raises(ValueError, match="Changed group"):
        testbed.collect(tmp_path, "fixed")


def test_saved_panel():
    if not testbed.OUT.exists():
        pytest.skip("Results have not been measured")
    import json
    from hashlib import sha256

    info = json.loads(testbed.OUT.read_bytes())
    assert info["protocol"] == r.PIN and info["attempts"] == info["repeated"] == 1280
    for path, field in (
        (r.__file__, "scoring"),
        (solve.__file__, "solver"),
        (testbed.__file__, "runner"),
        (testbed.RAW, "archive"),
    ):
        assert sha256(Path(path).read_bytes()).hexdigest() == info[field]
    rows = testbed.store.read(testbed.RAW, testbed.store.LIMIT)
    assert info["payload"] == testbed.hash_of(rows)
    assert (
        sum(item["result"]["steps"] for row in rows for item in row["rows"].values())
        == info["steps"]
    )
    assert [tuple(row["key"]) for row in rows] == testbed.seats.jobs("measure")
    assert all(set(row["rows"]) == set(r.PROFILES) for row in rows)
