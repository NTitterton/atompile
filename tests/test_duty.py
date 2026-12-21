import math
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY, REFERENCE, Mesh, Rotor
from nanollm.gears.tandem import Mount
from nanollm.geometry import Atoms
from nanollm.mechanics import EV_TO_PN_NM

NATIVE = Path(dynamics.__file__).with_name("_trajectory.so")
needs_native = pytest.mark.skipif(
    not (LIBRARY.exists() and NATIVE.exists()), reason="Compile gear kernels"
)
needs_cad = pytest.mark.skipif(not REFERENCE.exists(), reason="Load Moore CAD")


def test_schedule_checks():
    duty.Duty((900, 450, 1350, 900), 40)
    for loads in (
        (),
        [],
        (900, 0),
        (900, -900),
        (float("inf"),),
        (True,),
        ("9",),
        (810,) * 17,
        (2001,),
    ):
        with pytest.raises(ValueError):
            duty.Duty(loads, 50)
    for arg in (
        dict(dt_ps=1e-6),
        dict(support_nn=float("nan")),
        dict(start=False),
        dict(scale=1.15),
        dict(axial_delta=2.0),
    ):
        with pytest.raises(ValueError):
            duty.Duty((500,), 50, **arg)


def test_boundary_rejects_impulsive_restarts():
    x = np.zeros(len(duty.COLUMNS))
    assert duty.boundary(x, x) == 0
    for j in range(len(x)):
        y = x.copy()
        y[j] = 1.0e-5
        with pytest.raises(ValueError, match="Restart"):
            duty.boundary(x, y)


@needs_native
@pytest.mark.parametrize("sign", [-1, 1])
def test_changing_drag_agrees_with_closed_form(monkeypatch, sign):
    # An isolated flywheel is an integrator fixture. Bypass seating only here.
    monkeypatch.setattr(dynamics, "initialize", lambda *a, **kw: 0.0)
    xyz = np.array([[25.0, 0.0, 0.0], [-25.0, 0.0, 0.0]])
    rotor = Rotor(
        "test", 4, Atoms(np.array([6, 6], dtype=np.int8), xyz), np.empty((0, 2), dtype=int), "toy"
    )
    pair = Mesh(rotor, rotor)
    plan = duty.Duty(tuple(sign * x for x in (0.0005, 0.0025, 0.001)), 20, 0.02)
    result, trace = duty.run(pair, Mount(95, 0, 1), plan, record=True)
    assert result["status"] == "completed"
    assert result["steps"] == 12000
    assert trace.shape == (12001, len(duty.COLUMNS))
    np.testing.assert_allclose(trace[:, 0], np.arange(12001) * 0.02, rtol=0, atol=1e-12)
    assert np.all(np.diff(trace[:, 10]) >= 0)
    assert np.all(trace[:, 9] == 0)
    inertia = rotor.inertia * dynamics.INERTIA_CONVERSION
    initial = -sign * rotor.period / plan.pitch_ps
    omega = initial
    for i, m in enumerate(result["blocks"]):
        if i:
            assert m["start"] == result["blocks"][i - 1]["end"]
        gamma = abs(plan.loads[i] / EV_TO_PN_NM / initial) / inertia
        omega *= math.exp(-gamma * 80.0)
        assert m["end"]["omega_rad_ps"] == pytest.approx(omega, abs=1.0e-11)
        transfer = 0.5 * inertia * (initial**2 - omega**2)
        assert m["end"]["load_work_ev"] == pytest.approx(transfer, abs=1.0e-11)
    assert result["overall"]["positive_work_ev"] == 0.0
    assert result["overall"]["delta_energy_ev"] == pytest.approx(-transfer, abs=1.0e-11)
    high = duty.Duty(tuple(10 * x for x in plan.loads), 20, 0.02)
    stop, _ = duty.run(pair, Mount(95, 0, 1), high)
    assert stop["status"] == "slipped"
    assert stop["credit"] == 0.0 and stop["steps"] < result["steps"]


@needs_native
@needs_cad
@pytest.mark.parametrize("load", [360, -360])
def test_agrees_with_uninterrupted_drive(load):
    pair = Mesh.parse("P6-P6")
    mount = Mount(30.9, 5, 0)
    plan = duty.Duty((load,) * 2, 54.0, 0.02)
    result, trace = duty.run(pair, mount, plan, record=True)
    reference = dynamics.drive(
        pair, mount.span, mount.axial, 0, load, pitches=12, pitch_ps=54.0, dt=0.02, fast=True
    )
    assert result["status"] == reference.metrics["status"] == "completed"
    assert result["blocks"][0]["end"] == result["blocks"][1]["start"]
    np.testing.assert_allclose(trace[:, :10], reference.trace, atol=1e-6, rtol=1e-7)
    for key in (
        "steps",
        "positive_work_ev",
        "load_work_ev",
        "net_work_ev",
        "peak_reaction_nn",
        "delivery_fraction",
        "ratio_fraction",
        "peak_phase_teeth",
        "min_r_over_sigma",
    ):
        assert result["overall"][key] == pytest.approx(reference.metrics[key], abs=1e-7)


@needs_native
@needs_cad
def test_stop_on_early_collision():
    pair = Mesh.parse("P6-P6")
    r, x = duty.run(pair, Mount(31.65, 0, 0), duty.Duty((400, 800), 48.0, 0.02))
    assert x is None
    assert len(r["blocks"]) == 1
    assert r["status"] == "collision"
    assert r["steps"] < r["steps_per_turn"]
    assert not r["admissible"] and r["credit"] == 0
    with pytest.raises(ValueError, match="tooth"):
        duty.run(pair, Mount(31.65, 0, 0), duty.Duty((400,), 48.0, start=6))


def test_profiles_preserve_budget_and_every_tooth():
    from collections import Counter

    from nanollm.gears import duty_trials as study

    plan = study.settings()
    cases = list(study.cases(plan))
    assert cases == list(study.cases(plan))
    assert {c["case"] for c in cases} == set(range(1, 49))
    assert Counter(c["group"] for c in cases if c["refine"]) == dict.fromkeys(range(6), 2)
    assert len({(c["pitch_ps"], c["sign"], c["start"]) for c in cases}) == 48
    for case in cases:
        for profile in study.PROFILES:
            scheduled = study.schedule(plan, case, "regular", profile)
            assert scheduled.loads[0] == scheduled.loads[-1] == 900 * case["sign"]
            assert sum(scheduled.loads) == 3600 * case["sign"]
            assert abs(scheduled.axial_delta) <= 0.92
            assert abs(scheduled.span_delta) <= 0.23
            assert abs(scheduled.scale - 1.0) <= 0.01
            if case["refine"]:
                fine = study.schedule(plan, case, "refine", profile)
                assert fine.loads == scheduled.loads and fine.dt_ps == 0.5 * scheduled.dt_ps
            else:
                with pytest.raises(ValueError):
                    study.schedule(plan, case, "refine", profile)


def test_different_behavior_before_the_load_change_is_rejected():
    from dataclasses import asdict

    from nanollm.gears import duty_trials as study

    plan = study.settings()
    case = next(study.cases(plan))
    rows = {}
    for profile in study.PROFILES:
        spec = asdict(study.schedule(plan, case, "regular", profile))
        spec["loads"] = list(spec["loads"])
        rows[profile] = dict(
            schedule=spec, blocks=[dict(status="completed", steps=441)], status="completed"
        )
    study.check_group(plan, case, "regular", rows)
    rows["heavy_first"]["blocks"][0]["steps"] -= 1
    with pytest.raises(ValueError, match="first revolution"):
        study.check_group(plan, case, "regular", rows)
