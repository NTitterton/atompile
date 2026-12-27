"""One mounting error must mean the same physical launch for either motor."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from test_torque import native, pair, params

from nanollm.gears import duty
from nanollm.rival import game
from nanollm.transmission import torque
from nanollm.workshop import constant_motor as motor


def test_locked_budget_and_groups():
    cfg = motor.settings()
    panel, choices, installs = motor.plan("test")
    assert [b.program for b in choices] == list(cfg["choices"].values())
    assert len(installs) == 192
    total = 192
    for key in ("refine", "endurance"):
        spec, builds, cases = motor.plan(key)
        assert choices == builds
        assert cases == installs[: len(cases)]
        assert spec["mode"] == game.settings()[key]
        total += len(cases)
    assert total * 12 == cfg["launches"] == 2976
    assert panel["mode"]["dt"] == 0.005
    with pytest.raises(ValueError):
        motor.plan("validation")


def test_motor_indices_and_disturbances():
    mode = game.settings()["test"]
    b = game.Build(0, 59, 81.5, -5.75, 5)
    for i in (0, 3, 7):
        stress = game.Installation(i, 0.5, -0.5, 0.3, -0.1, 0.4)
        expected, setting = game.placement(b, stress)
        for trial, (sign, cold) in zip(stress.trials(), game.MODES, strict=True):
            pair_, mount, req = motor.prepare(b, trial, mode)
            mesh, span, axial, clock = duty.prepare(pair_, mount, req)
            np.testing.assert_array_equal(mesh.driver.atoms.xyz, expected.driver.atoms.xyz)
            assert mesh.follower is expected.follower
            assert clock == setting.clock == (b.clock - i) % 16
            assert span == b.span + trial["span_delta"]
            assert axial == b.axial + trial["axial_delta"]
            assert sign * req.loads[0] > 0 and cold == trial["cold"]
            assert req.scale == trial["scale"] and req.pitch_ps == trial["pitch_ps"]


@native
@pytest.mark.parametrize("sign", [-1, 1])
def test_every_impulse_and_retained_extrema(sign):
    p = params()
    p[11] *= sign
    z = torque.integrate(pair(), p, 400)
    row = dict(
        dt_ps=p[7],
        driver_inertia_ev_ps2=p[8],
        follower_inertia_ev_ps2=p[9],
        torque_pn_nm=p[11] * torque.EV_TO_PN_NM,
        drag_ev_ps=-p[9] * np.log(p[10]) / p[7],
        requested_steps=400,
        steps=len(z) - 1,
        pitches=16,
    )
    result = motor.sample(row, z)
    assert set(result["steps"]) == motor.regular(row) | set(motor.peaks(z))
    assert result["motion"] == z[result["steps"]].tolist()
    for col in (2, 3, 5, 11):
        alt = z.copy()
        alt[1, col] += 0.003
        with pytest.raises(ValueError, match="impulse"):
            motor.check_dynamics(alt, row)


def test_empty_motion_for_unseated_only():
    r = motor.sample(dict(status="unseated"), None)
    assert motor.check_samples(r, None, None, contacts=True) is None
    r["steps"] = [0]
    with pytest.raises(ValueError, match="Unseated"):
        motor.check_samples(r, None, None, contacts=False)
    with pytest.raises(ValueError, match="Missing"):
        motor.sample(dict(status="completed"), None)


def test_partial_rerun_detects_a_changed_record():
    path = motor.ev.record_path(motor.ROOT / "test", 0)
    if not path.is_file():
        pytest.skip("Optional fixed-torque records")
    spec, builds, cases = motor.plan("test")
    row = motor.league.restore(path)
    args = motor.fingerprint(spec), 0, builds, cases[0], spec["mode"]
    motor.verify(row, *args)
    for column in ("cold", "gain", "torque_pn_nm", "admissible", "steps"):
        other = copy.deepcopy(row)
        r = other["measurements"]["trained"][0]["result"]
        r[column] = not r[column] if type(r[column]) is bool else r[column] + 1
        with pytest.raises(ValueError):
            motor.verify(other, *args)
    trial = next(t for rows in row["measurements"].values() for t in rows if t["motion"])
    trial["motion"][-1][1] += 0.001
    with pytest.raises(ValueError):
        motor.verify(row, *args)
