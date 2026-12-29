import json
import math
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.workshop import warm_rim as m
from nanollm.workshop import warm_starts as p


def small():
    a = np.array([[0.0, 0.0, 1.0], [10, 0, 3], [13, 3, 2], [38, 1, 0], [40, 0, 0], [0, -46, 2]])
    ref = a.copy()
    ref[3, 0] += 2.5
    return m.Fixture(np.array([6, 1, 6, 1, 6, 1]), a, ref)


def empty(x):
    return 0.0, np.zeros_like(x)


def test_share_and_constraints():
    b = small()
    assert len(b.mass) == 7
    assert b.free.tolist() == [2, 3] and b.hub.tolist() == [0, 1]
    q = b.q0.copy()
    q[-1] = 0.08
    q[0] += 1.0
    x = b.place(q)
    v = np.arange(1.0, 8.0)
    vel = b.velocity(x, v)
    np.testing.assert_allclose(np.linalg.norm(x[b.rim, :2], axis=1), [40.0, 46.0])
    assert np.array_equal(x[b.hub], b.x0[b.hub])
    assert not vel[b.hub].any()
    assert np.array_equal(vel[b.free], v[:-1].reshape(-1, 3))
    assert np.sum(vel**2 * b.atomic[:, None]) / 2 == pytest.approx(b.kinetic(v), rel=2e-15)
    with pytest.raises(m.Instability):
        b.place(q * 2)


def test_virtual_work():
    b = small()
    q = b.q0.copy()
    q[-1] = -0.03
    q[4] += 0.5
    v = np.linspace(-0.5, 2.0, len(q))
    x = b.place(q)
    f = np.arange(1.0, x.size + 1.0).reshape(-1, 3)
    h = 2e-6
    dx = (b.place(q + h * v) - b.place(q - h * v)) / (2 * h)
    np.testing.assert_allclose(b.velocity(x, v), dx, rtol=1e-8, atol=3e-9)
    assert np.sum(f * dx) == pytest.approx(np.dot(b.project(x, f), v), rel=1e-9)


@pytest.mark.parametrize("load", [1000, -1000])
def test_free_rotor_work(load):
    b = small()
    a = m.Motion(b, empty, b.q0, np.zeros_like(b.q0), 0.25, load)
    for _ in range(100):
        a.advance()
    tau = load / m.EV_TO_PN_NM
    t = 100 * 0.25e-3
    assert a.state.q[-1] == pytest.approx(t**2 * tau / (2 * b.inertia), rel=1e-13)
    assert a.state.v[-1] == pytest.approx(t * tau / b.inertia, rel=1e-13)
    assert a.peak < 1e-14
    assert a.heat == 0.0
    assert a.totals()[1] > 0
    assert not b.q0[-1]
    raw = np.frombuffer(a.state.packed(b), dtype="<f8").reshape(-1, 9)
    assert np.array_equal(raw[:, :3], a.state.x)
    assert np.array_equal(raw[:, 3:6], b.velocity(a.state.x, a.state.v))
    assert not raw[:, 6:].any()


def test_exact_bath_coupling_without_forces():
    b = small()
    baths = [m.Heat(b, 123, 1, 300, 5, h * 1e-3, coarse=h == 0.25) for h in [0.25, 0.125]]
    assert np.array_equal(baths[0].initial, baths[1].initial)
    coarse, fine = [
        m.Motion(b, empty, b.q0, heat.initial, h, bath=heat)
        for heat, h in zip(baths, [0.25, 0.125], strict=True)
    ]
    for _ in range(20):
        coarse.advance()
        fine.advance()
        fine.advance()
        np.testing.assert_allclose(coarse.state.v, fine.state.v, rtol=1e-12, atol=1e-12)
        assert coarse.heat == pytest.approx(fine.heat, abs=1e-13)
    assert coarse.peak < 1e-14
    assert fine.peak < 1e-14
    assert coarse.heat
    assert not coarse.totals()[1]
    with pytest.raises(ValueError):
        m.Motion(b, empty, b.q0, baths[0].initial, 0.25, 1000, bath=baths[0])
    with pytest.raises(ValueError):
        m.Motion(b, empty, b.q0, baths[0].initial, 0.125, bath=baths[0])


def test_time_reversal_and_step_order():
    b = small()

    def spring(x):
        r = x - b.x0
        return float(np.sum(r**2) / 2), -r

    q = b.q0.copy()
    q[3] += 0.05
    q[-1] += 0.012
    v = np.linspace(-1.0, 1.0, len(q))
    errors = []
    for h in [0.25, 0.125]:
        a = m.Motion(b, spring, q, v, h, -1000)
        for _ in range(m.count(20, h)):
            a.advance()
        errors.append(a.peak)
        rev = m.Motion(b, spring, a.state.q, -a.state.v, h, -1000)
        for _ in range(m.count(20, h)):
            rev.advance()
        np.testing.assert_allclose(rev.state.q, q, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rev.state.v, -v, rtol=0, atol=1e-11)
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.005)


def test_bad_inputs():
    b = small()

    def bad(x):
        return np.nan, np.zeros_like(x)

    with pytest.raises(m.Instability):
        m.Motion(b, bad, b.q0, b.q0, 0.125)
    for t, h in [(1, 0), (0, 1), (1, math.inf), (1, 0.3)]:
        with pytest.raises(ValueError):
            m.count(t, h)
    x = b.x0.copy()
    x[-1, 1] += 0.1
    with pytest.raises(ValueError, match="Distorted"):
        m.Fixture(np.ones(len(x), dtype=int), b.x0, x)


def test_thermal_inventory():
    cfg = p.settings()
    ref = p.dependencies(cfg)["compliance"]["readings"]["reference"]
    ideal = p.controls(ref, small(), cfg)
    assert ideal["static_mdeg"] == pytest.approx(18.81569, abs=0.00001)
    assert ideal["equilibrium_sigma_mdeg"] == pytest.approx(66.82265, abs=0.00001)
    assert ideal["elastic_energy_over_kBT"] == pytest.approx(0.03964, abs=0.00002)
    jobs = p.jobs(cfg)
    assert len(jobs) == 33
    assert sum(row["steps"] for row in jobs) == 882000
    assert len({r["id"] for r in jobs}) == len(jobs)
    for j in jobs:
        if j["step_fs"] == cfg["check_step_fs"]:
            other = [
                r for r in jobs if j["gear"] == r["gear"] and j["seed"] == r["seed"] and r != j
            ]
            assert len(other) == 1 and 2 * other[0]["steps"] == j["steps"]
    plan = Path("reports/warm-rim-plan.json")
    if plan.exists():
        d = json.loads(plan.read_bytes())
        assert d["cases"] == jobs and d["config"] == p.PIN
        assert all(digest(Path(s)) == sha for s, sha in d["sources"].items())
        assert all(g["torque_error_pN_nm"] <= 0.1 for g in d["fixtures"])
