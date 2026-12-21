"""The two drives share a clock and installation but have independent motion."""

import base64
import math

import numpy as np
import pytest

from atompile import turns


def records(load=-1080):
    direction = math.copysign(1, load)
    condition = dict(
        setup=1,
        mode="warm",
        design="compact_both",
        driver_edit=60,
        follower_edit=57,
        start=2,
        clock=1,
        span_angstrom=140.5,
        axial_angstrom=4.5,
        sigma_multiplier=1.001,
        dt_ps=0.02,
        pitch_ps=150,
        load_pn_nm=load,
        support_nn=8.0,
        target_turns=3,
    )
    stats = dict(
        steps=720000,
        elapsed_ps=14400.0,
        delivery_fraction=0.7,
        load_work_ev=30.0,
        peak_reaction_nn=4.0,
    )
    fixed = []
    motor = []
    for step in [0, 1083, 1500, 360000, 720000]:
        p = step / 720000
        measurement = dict(step=step, time_ps=step * 0.02, phase_teeth=0.0, load_work_ev=p * 30)
        start = math.pi + 1.5 * math.tau / 32
        x = direction * 6 * math.tau * p
        fixed.append(dict(measurement, drive_rad=x, output_rad=start - 0.5 * x))
        motor.append(
            dict(
                measurement,
                driver_rad=0.5 * x,
                follower_rad=start - 0.25 * x,
                travel_angstrom=0.03 * p,
            )
        )
    control = dict(
        condition, sha256="x", status="completed", samples=fixed, whole=stats, passed=True
    )
    powered = dict(
        condition,
        **stats,
        sha256="y",
        status="completed",
        samples=motor,
        applied_torque_pn_nm=load / 2,
        stiffness_n_m=100.0,
        follower_turns=-direction * 1.5,
        admissible=False,
        failures=["throughput", "settled"],
        prescribed_passed=True,
        prescribed_delivery=0.7,
        prescribed_sha256="x",
    )
    return powered, control


@pytest.mark.parametrize("load", [-1080, -720, 720, 1080])
def test_turns_preserve_motion_and_clock(load):
    powered, control = records(load)
    fixed = turns.trace(control, False)
    out = turns.match(powered, control, fixed)
    assert out["fixed"]["turns"] == pytest.approx(3)
    assert out["motor"]["turns"] == pytest.approx(1.5)
    assert out["motor"]["work"] == pytest.approx(30)
    assert out["motor"]["failures"] == ["throughput", "settled"]
    motion = np.frombuffer(base64.b64decode(out["motor"]["data"]), dtype="<f4").reshape(-1, 5)
    np.testing.assert_allclose(motion[:, 0], [0, 21.66, 30, 7200, 14400])
    assert motion[-1, 3] == pytest.approx(0.03)
    assert np.sign(motion[-1, 1]) == np.sign(load)


@pytest.mark.parametrize(
    "change",
    [
        dict(start=5),
        dict(axial_angstrom=3.0),
        dict(applied_torque_pn_nm=540.0),
        dict(stiffness_n_m=80),
        dict(prescribed_sha256="xx"),
        dict(prescribed_passed=False),
        dict(prescribed_delivery=0.1),
        dict(design="wide_stock"),
    ],
)
def test_changed_control(change):
    motor, control = records()
    with pytest.raises(ValueError, match="Mismatched"):
        turns.match(dict(motor, **change), control, turns.trace(control, False))


@pytest.mark.parametrize(
    "change", [dict(step=3), dict(follower_rad=1.0), dict(load_work_ev=32), dict(time_ps=0)]
)
def test_motion_must_match_saved_stats(change):
    motor, _ = records()
    motor["samples"][2].update(change)
    with pytest.raises(ValueError, match="Inconsistent"):
        turns.trace(motor, True)


def test_viewer_writes_only_to_a_new_location(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        turns.export(tmp_path, tmp_path / "output.html")
    with pytest.raises(ValueError, match="setup"):
        turns.export(tmp_path / "archive", tmp_path / "output.html", setup=64)
