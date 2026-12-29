"""Independently sum the momentum and energy in exponential brake updates."""

import math

import numpy as np
import pytest

from atompile import brake as b


def trace(v, inertia=3.0, dt=0.05, drag=35.0):
    decay = math.exp(-dt * drag / inertia)
    first = np.asarray(v, dtype=float)
    last = first * decay
    moved = (first + last) * 0.5 * dt
    impulse = (first - last) * inertia
    work = 0.5 * inertia * np.sum(first**2 - last**2)
    result = b.components(
        inertia_ev_ps2=inertia,
        drag_ev_ps=drag,
        step_ps=dt,
        steps=len(v),
        advance_rad=float(moved.sum()),
        work_eV=float(work),
    )
    return moved / dt, impulse.sum(), work, result


@pytest.mark.parametrize(
    "velocity", [(2.0, 2.0, 2.0), (1.0, -1.0), (1.0, 2.0, 3.0, 4.0), (-3.0, -1.0), (0.0,)]
)
def test_identity(velocity):
    avg, impulse, work, read = trace(velocity)
    duration = len(velocity) * 0.05
    assert read["mean_torque_pN_nm"] == pytest.approx(impulse / duration * b.EV_TO_PN_NM)
    assert read["mean_speed_rad_ps"] == pytest.approx(avg.mean())
    assert read["power_nW"] == pytest.approx(work / duration * b.EV_PER_PS_TO_NW)
    assert read["uniform_eV"] + read["variable_eV"] == pytest.approx(work)
    assert read["rms_deviation_rad_ps"] == pytest.approx(avg.std(), abs=1e-7)
    if work:
        assert read["variable_share"] == pytest.approx(avg.var() / np.mean(avg**2))
    else:
        assert read["variable_share"] is None


def test_constant_speed_bound():
    with pytest.raises(ValueError, match="bound"):
        b.components(
            inertia_ev_ps2=1.0, drag_ev_ps=1.0, step_ps=0.01, steps=10, advance_rad=1.0, work_eV=1.0
        )
    for speed in [True, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="input"):
            b.components(
                inertia_ev_ps2=1.0,
                drag_ev_ps=1.0,
                step_ps=0.01,
                steps=10,
                advance_rad=speed,
                work_eV=10.0,
            )


def trial(drive="torque", sign=1, cold=False):
    r = 0.9
    t = 42.0
    angle = r * b.PITCH_RAD * 16
    duration = t * (16 + 0.5 * (drive == "speed" and cold))
    n = int(duration / 0.005)
    return dict(
        drive=drive,
        load_pn_nm=sign * 925.0,
        pitch_ps=t,
        cold=cold,
        steps=n,
        requested_steps=n,
        pitches=16,
        status="completed",
        dt_ps=0.005,
        elapsed_ps=duration,
        load_work_ev=43.0,
        ratio_fraction=r,
        throughput=r,
        follower_turns=-sign * angle / math.tau,
        follower_inertia_ev_ps2=75000000 * b.DA_A2_TO_EV_PS2,
        drag_ev_ps=925.0 * t / b.EV_TO_PN_NM / b.PITCH_RAD,
    )


def test_drive_conversion():
    for sign in (-1, 1):
        torque = b.measurement(trial(sign=sign))
        speed = b.measurement(trial("speed", sign), moment_da_a2=75000000.0)
        cold = b.measurement(trial("speed", sign, True), moment_da_a2=75000000.0)
        assert torque == pytest.approx(speed)
        assert cold["power_nW"] < speed["power_nW"]
        assert torque["mean_torque_pN_nm"] == pytest.approx(925 * 0.9, rel=1e-5)


@pytest.mark.parametrize(
    "name,x",
    [
        ("throughput", -0.9),
        ("dt_ps", 0.01),
        ("status", "slipped"),
        ("load_pn_nm", 0),
        ("cold", 1),
        ("pitch_ps", float("nan")),
        ("steps", -1),
        ("drag_ev_ps", 0),
        ("load_work_ev", -1),
    ],
)
def test_corrupt(name, x):
    with pytest.raises(ValueError):
        b.measurement({**trial(), name: x})


def test_different_follower():
    with pytest.raises(ValueError, match="inertia"):
        b.measurement(trial(), moment_da_a2=5.0)
    with pytest.raises(ValueError, match="inertia"):
        b.measurement(trial("speed"))
