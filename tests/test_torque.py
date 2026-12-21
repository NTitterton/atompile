"""Independent checks of the two freely accelerating shafts."""

import math

import numpy as np
import pytest

from nanollm.gears import duty
from nanollm.gears.parts import LIBRARY, Mesh, Rotor
from nanollm.gears.tandem import Mount
from nanollm.geometry import Atoms
from nanollm.transmission import torque

native = pytest.mark.skipif(
    not torque.LIBRARY.exists() or not LIBRARY.exists(), reason="Build both gear kernels"
)


def pair():
    def make(n):
        xyz = np.array([[2.0, 0.2, 0.0], [2.0, -0.5, 1.0], [1.0, 0.0, -1.0]])
        return Rotor("ring", n, Atoms(np.array([6, 1, 6]), xyz), np.array([[0, 1], [0, 2]]), "test")

    return Mesh(make(8), make(16))


def params(span=7.8):
    return [
        span,
        0.2,
        1.01,
        math.pi / 4,
        math.pi / 8,
        math.pi,
        0.002,
        0.005,
        8,
        15,
        0.999,
        1.3,
        0.08,
        -0.04,
    ]


@native
@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_unmeshed_flywheels_match_analytic_acceleration_and_drag(sign):
    p = params(40)
    p[11:] = [sign * x for x in p[11:]]
    trace = torque.integrate(pair(), p, 120)
    t, x, y, u, v, work = trace.T[:6]
    assert len(t) == 121
    np.testing.assert_allclose(x, p[12] * t + 0.5 * p[11] / p[8] * t**2, atol=1e-14)
    np.testing.assert_allclose(u, p[12] + p[11] / p[8] * t, atol=1e-14)
    np.testing.assert_allclose(v, p[13] * p[10] ** np.arange(len(v)), atol=1e-14)
    np.testing.assert_allclose(work, 0.5 * p[9] * (v[0] ** 2 - v**2), atol=1e-14)
    np.testing.assert_allclose((x - x[0]) * p[11], 0.5 * p[8] * (u**2 - u[0] ** 2), atol=1e-14)
    assert np.all(trace[:, 6:12] == 0)
    assert np.sign(y[-1] - y[0]) == -sign


@native
@pytest.mark.parametrize("span", [7.75, 7.0, 5.4])
def test_contact_force_and_torque_direct_reference(span):
    p = params(span)
    got = torque.integrate(pair(), p, 800)
    ref = torque.integrate(pair(), p, 800, reference=True)
    np.testing.assert_allclose(got, ref, atol=4e-11, rtol=5e-11)
    assert abs(got[0, 10]) > 1e-6 and abs(got[0, 11]) > 1e-6
    if span < 6:
        assert len(got) == 1 and got[0, 12] < 0.62
    else:
        assert got[-1, 13] > 0.45 and len(got) < 801


def test_initialization_failure_is_a_failure(monkeypatch):
    def fail(*args):
        raise ValueError("No initial collision-free mesh")

    monkeypatch.setattr(torque.dynamics, "initialize", fail)
    r, trace = torque.run(pair(), Mount(7.0, 0, 0), duty.Duty((-900,), 50), record=True)
    assert trace is None and r["status"] == "unseated" and r["credit"] == 0
    assert r["torque_pn_nm"] == -450 and r["pitches"] == 16
    assert r["requested_steps"] == 160000
    assert r["target_driver_rad_ps"] < 0


def test_validate_protocol():
    m = Mount(7.0, 0, 0)
    for options in (
        dict(pitches=0),
        dict(pitches=1.1),
        dict(gain=np.nan),
        dict(cold=1),
        dict(gain=True),
    ):
        with pytest.raises(ValueError):
            torque.run(pair(), m, duty.Duty((500,), 30), **options)
    with pytest.raises(ValueError):
        torque.run(pair(), m, duty.Duty((500, 1000), 30))
    with pytest.raises(ValueError):
        torque.integrate(pair(), [0] * 13, 5)


def test_stall_credit_and_energy_audit():
    config = dict(
        requested_steps=8,
        dt_ps=0.01,
        ratio=0.5,
        target_driver_rad_ps=0.2,
        torque_pn_nm=torque.EV_TO_PN_NM,
        driver_inertia_ev_ps2=3,
        follower_inertia_ev_ps2=10,
        ideal_work_ev=0.016,
        request=dict(support_nn=8),
    )
    trace = np.zeros((9, 14))
    t = np.arange(len(trace)) * 0.01
    trace[:, 0] = t
    trace[:, 12] = 0.9
    stalled = torque.metrics(trace, config)
    assert not stalled["admissible"] and stalled["credit"] == 0
    assert "throughput" in stalled["failures"] and "settled" in stalled["failures"]
    trace[:, 1] = 0.2 * t
    trace[:, 2] = -0.1 * t
    trace[:, 3:5] = [0.2, -0.1]
    trace[:, 5] = 0.2 * t
    passed = torque.metrics(trace, config)
    assert passed["admissible"] and passed["credit"] == 1
    trace[-1, 5] += 0.002
    changed = torque.metrics(trace, config)
    assert not changed["admissible"] and changed["failures"] == ["energy"]
    trace[-1, 5] -= 0.01
    with pytest.raises(ValueError):
        torque.metrics(trace, config)
    with pytest.raises(ValueError):
        torque.metrics(trace[:-1], config)


@native
def test_cold_does_not_supply_initial_speed(monkeypatch):
    monkeypatch.setattr(torque.dynamics, "initialize", lambda *args: 0.0)
    r, trace = torque.run(
        pair(), Mount(8.0, 0, 0), duty.Duty((500,), 20), cold=True, pitches=2, record=True
    )
    assert trace[0, 3] == trace[0, 4] == 0
    assert r["status"] in ("slipped", "collision")
    assert r["credit"] == 0 and r["steps"] == len(trace) - 1


def test_common_panel_draws_and_controls():
    from nanollm.transmission import torque_panel as study

    cfg = study.read(study.PLAN)
    rows = list(study.cases(cfg))
    assert sorted(r["case"] for r in rows) == list(range(96))
    assert len(cfg["programs"]) == 8
    assert sum(r["refine"] for r in rows) == 24
    for g in range(12):
        subset = [r for r in rows if r["group"] == g]
        assert len({(r["pitch_ps"], r["load_pn_nm"]) for r in subset}) == 1
        assert {r["start"] for r in subset} == set(range(8))
        assert sum(r["refine"] for r in subset) == 2
        for c in subset:
            req = study.schedule(cfg, c, "regular")
            if c["refine"]:
                fine = study.schedule(cfg, c, "refine")
                assert fine.dt_ps == req.dt_ps / 2 and fine.loads == req.loads
            else:
                with pytest.raises(ValueError):
                    study.schedule(cfg, c, "refine")
    assert rows == list(study.cases(cfg))


def test_paired_record_with_different_warm_seats_is_invalid():
    from nanollm.transmission import torque_panel as study

    cfg = study.read(study.PLAN)
    raw = dict(
        inputs={"case": 1}, trials={k: dict(initial_phase_teeth=0.0) for k in cfg["conditions"]}
    )
    data = dict(**raw, sha256=study.fingerprint(raw))
    study.check_block(data, raw["inputs"], cfg)
    data["trials"]["prescribed"]["initial_phase_teeth"] = 0.005
    with pytest.raises(ValueError, match="trial"):
        study.check_block(data, raw["inputs"], cfg)
    data["sha256"] = study.fingerprint(raw)
    with pytest.raises(ValueError, match="warm engagement"):
        study.check_block(data, raw["inputs"], cfg)


def test_speed_config_and_prior_choices_have_distinct_digests(monkeypatch):
    from pathlib import Path

    from atompile import torque as package
    from nanollm.transmission import torque_panel as study

    cfg = Path("configs/speed.json")
    winners = study.read(study.SPEED)["choices"]
    plan = dict(
        sources={cfg.name: package.digest(cfg)},
        designs={
            name: dict(table="speed", program=winners[key])
            for name, key in (("tip", "anchor"), ("expanded", "expanded"))
        },
    )
    hashes = package.speed_sources(plan)
    assert set(hashes) == {"reports/speed.json", "configs/speed.json"}
    assert len(set(hashes.values())) == 2
    original = package.digest
    for path in (cfg, study.SPEED):
        monkeypatch.setattr(
            package, "digest", lambda f, p=path: "0" * 64 if f == p else original(f)
        )
        with pytest.raises(ValueError, match="speed inputs"):
            package.speed_sources(plan)
    monkeypatch.setattr(package, "digest", original)
    plan["designs"]["tip"]["program"][1] += 1
    with pytest.raises(ValueError, match="prior speed program"):
        package.speed_sources(plan)
