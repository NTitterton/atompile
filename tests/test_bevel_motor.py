"""Bounded drive integration and accounting on both signs of the right-angle mesh."""

from dataclasses import replace

import numpy as np
import pytest

from nanollm.bevel import dynamics as d
from nanollm.bevel import motor, shafts, study

MOUNT = d.Design(d.Mount(1.375, 1.375, -0.07), 0.001, 3 / 32, -1 / 24)


@pytest.mark.parametrize(
    "bad",
    [
        dict(bias=-0.1),
        dict(limit=float("nan")),
        dict(gain=1j),
        dict(inertia=0.999),
        dict(interval_ps=0),
        dict(gain=True),
        dict(limit=22),
    ],
)
def test_bounds(bad):
    with pytest.raises(ValueError):
        motor.Motor(**bad)


def test_preloaded_rotation_is_charged():
    q = d.Run(7, -360, False, 0.02, 1)
    sim = motor.solve(MOUNT, q, shafts.load(), motor.Motor(0, 0, 0))
    t = sim.trace
    row = motor.summarize(sim)
    assert row["initial_ke_ev"] > 0
    assert row["net_ev"] == row["motor_positive_ev"] == row["peak_input_pn_nm"] == 0
    assert np.all(t[:, 25] == 0)
    assert row["change_ev"] < 0 and row["load_ev"] > 0
    assert row["delivery"] == pytest.approx(row["load_ev"] / -row["change_ev"])
    assert motor.grade(row, study.settings()["gates"])["credit"] == 0


def test_immediate_collision_keeps_no_applied_torque():
    q = d.Run(10, 810, True, 0.02, 1)
    sim = motor.solve(d.Design(phase=0.35), q, shafts.load(), motor.Motor())
    r = motor.summarize(sim)
    assert len(sim.trace) == 1 and r["status"] == "collision"
    assert r["peak_input_pn_nm"] == 0 and r["late_input"] is None
    assert r["initial_ke_ev"] == r["final_ke_ev"] == 0
    assert motor.grade(r, study.settings()["gates"])["credit"] == 0


@pytest.mark.parametrize(
    "cold,load,extra", [(True, -720, 1), (False, 810, 8), (False, -810, 2), (True, 720, 3)]
)
def test_both_kicks_and_measured_commands(cold, load, extra):
    q = d.Run(9, load, cold, 0.01, 1)
    m = motor.Motor(1, 5, 2, extra, 0.5)
    sim = motor.solve(MOUNT, q, shafts.load(), m)
    r = motor.summarize(sim)
    t = sim.trace
    dt = q.end / q.steps
    assert len(t) > 2 * m.stride(q)
    a, b = t[:, 1], t[:, 2]
    v, u = t[:, 3], t[:, 24]
    torque = t[:-1, 25]
    assert np.all((torque * q.load) >= 0)
    assert r["peak_input_pn_nm"] <= 2 * abs(load) + 1e-9
    assert r["initial_ke_ev"] == pytest.approx(
        0
        if cold
        else 0.5 * (d.assembly().drive.inertia * extra + d.assembly().output.inertia) * q.omega**2
    )
    for i in range(0, len(t) - 1, 50):
        ref = min(t[i, 0] / 9, 1) if cold else 1.0
        value = (load / d.TORQUE) * min(2, max(0, 1 + 5 * (ref - u[i] / q.omega)))
        np.testing.assert_allclose(torque[i : i + 50], value, atol=1e-12)
    ia = extra * d.assembly().drive.inertia
    ib = d.assembly().output.inertia
    mid = u[:-1] + 0.5 * dt * (torque + t[:-1, 6]) / ia
    np.testing.assert_allclose(a[1:] - a[:-1], dt * mid, atol=1e-14, rtol=0)
    np.testing.assert_allclose(u[1:], mid + 0.5 * dt * (torque + t[1:, 6]) / ia, atol=1e-14, rtol=0)
    first = v[:-1] + 0.5 * dt * t[:-1, 7] / ib
    last = first * np.exp(-dt * abs(load / (q.omega * d.TORQUE * ib)))
    np.testing.assert_allclose(b[1:] - b[:-1], 0.5 * dt * (first + last), atol=1e-14, rtol=0)
    np.testing.assert_allclose(v[1:], last + 0.5 * dt * t[1:, 7] / ib, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        np.diff(t[:, 4]), 0.5 * ib * (first**2 - last**2), atol=1e-13, rtol=0
    )
    assert r["net_ev"] == pytest.approx(torque @ np.diff(a), abs=1e-12)
    assert r["motor_positive_ev"] == pytest.approx(
        np.maximum(0, dt * mid * torque).sum(), abs=1e-12
    )
    assert r["relative_error"] < 0.005
    t[1, 25] = t[0, 25] + 0.01
    with pytest.raises(ValueError, match="Command"):
        motor.summarize(sim)


def test_independent_torque_and_frame_extrema():
    q = d.Run(36, 810, False, 0.02, 1)
    support = shafts.load()
    sim = motor.solve(MOUNT, q, support, motor.Motor(1, 6, 2, 8))
    t = sim.trace
    for i in (0, len(t) // 4, len(t) - 1):
        alpha, beta = t[i, 1:3]
        f = motor.contact.oracle(d.assembly(), MOUNT.mount, alpha, beta)
        np.testing.assert_allclose(f[:4], np.r_[t[i, 18], t[i, 9:12]], atol=1e-9)
        np.testing.assert_allclose(f[4:6] + t[i, 21:23], t[i, 6:8], atol=1e-9)
    r = motor.summarize(sim)
    assert r["peak_nn"]["mesh"] == pytest.approx(d.NN * np.linalg.norm(t[:, 9:12], axis=1).max())
    m = replace(sim.settings, interval_ps=0.05)
    assert m.stride(q) == 2
    assert not np.array_equal(motor.command_trace(sim._replace(settings=m)), t[:, 25])


def test_study_pairing_and_replay(monkeypatch):
    import importlib
    from collections import Counter
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    experiment = importlib.import_module("bounded_bevel")
    cfg, base = experiment.settings()
    items = list(experiment.agenda(cfg, base))
    assert Counter(j.stage for j in items) == dict(
        examples=10, test=320, repeat=80, duration=48, cold=48
    )
    assert (
        experiment.plan(items)["agenda"]
        == "9f52c87a80d8956582b451e77b0f371236c60540f5c6b2781622804d6cb3cfde"
    )
    first = {}
    for a, b in zip(items[::2], items[1::2], strict=True):
        assert a == replace(b, trial=replace(b.trial, load=-b.trial.load))
        assert a.trial.load > 0
        if a.stage == "test":
            assert first.setdefault(a.case, a.design) == a.design
        elif a.stage != "examples":
            assert a.design == first[a.case]
    # Only the nominal example enters this test. Shorten the time window for the unit test.
    sample = replace(items[0], trial=d.Run(6, 810, False, 0.02, 1))
    r = experiment.measure(cfg, base, sample, shafts.load())
    assert experiment.check(cfg, base, sample, r) == experiment.fingerprint(r)
    for k in ("credit", "load_ev", "net_ev", "stride", "input_fraction", "initial_ke_ev", "dt_ps"):
        v = r[k] + 2
        with pytest.raises(ValueError):
            experiment.check(cfg, base, sample, dict(r, **{k: v}))
    tr = np.ones((201, 26))
    assert experiment.prefix(tr, 100) == experiment.prefix(tr[:101], 100)
    tr[100, -1] = 3
    v = experiment.prefix(tr, 100)
    tr[100, -1] = 2
    assert experiment.prefix(tr, 100) == v
    tr[99, -1] = 2
    assert experiment.prefix(tr, 100) != v
    tr[99, -1] = 1
    tr[100, 1] = 2
    assert experiment.prefix(tr, 100) != v
