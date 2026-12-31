"""Keep audit observations and live controller inputs separate."""

from copy import deepcopy

import pytest
from test_torque_rise_run import source

from atompile import startup_readings as a


def test_launch_population_and_order():
    sizes = a.sizes()
    assert a.CALIBRATION[0] == a.fb.TRAIN
    assert len(set(a.CALIBRATION)) == 3 and len(set(a.PRACTICE)) == 192
    assert set(a.CALIBRATION).isdisjoint(a.PRACTICE)
    assert {n for n, *_ in a.PRACTICE} == set(a.fb.NAMES)
    assert sizes["starts"] == dict(calibration=3, practice=192)
    assert sizes["launches"] == sizes["readings"] == dict(calibration=9, practice=3072)
    assert sizes["reference"]["practice"] == 768
    assert sizes["rotors"]["geometry"] == 5 and len(set(a.PROFILES["practice"])) == 16


def command(profile, count=169):
    return dict(
        profile=profile,
        driver_ratio=[k / 100 for k in range(count)],
        follower_ratio=[k / 200 for k in range(count)],
        gain=[1.5] * count,
    )


@pytest.mark.parametrize("profile", a.PROFILES["practice"])
def test_inputs_are_from_the_previous_cutoff_or_earlier(profile):
    r = command(profile)
    moves = list(a.decisions(r))
    if profile in (*a.slow.LIVE, "live", "driver12", "delayed12"):
        period = a.schedule(profile)
        assert len(moves) == 168 // period - 1
        assert moves[0]["time_ps"] == 0.5 * period
        assert moves[-1]["time_ps"] == 84 - 0.5 * period
        assert all(set(x) == {"time_ps", "read_ps", "driver", "follower", "target"} for x in moves)
        for i, x in enumerate(moves, 1):
            assert x["read_ps"] == 0.5 * period * (i - (profile == "delayed12"))
            assert x["driver"] == x["read_ps"] / 50
            if profile == "driver12":
                assert x["follower"] is None
            else:
                assert x["follower"] == x["read_ps"] / 100
    else:
        assert not moves


def test_censor_after_termination_and_between_updates():
    trace = command("every12", 24)
    assert not list(a.decisions(trace))
    trace = command("every12", 25)
    expected = list(a.decisions(trace))
    assert len(expected) == 1 and expected[0]["time_ps"] == 12
    trace["driver_ratio"][23] = -17
    trace["follower_ratio"][21] = float("nan")
    assert list(a.decisions(trace)) == expected
    with pytest.raises(ValueError):
        list(a.decisions(command("invented")))


@pytest.mark.parametrize("sign", [1, -1])
def test_impulse_and_signed_work_on_a_partial_hold(sign):
    entry = dict(
        command("live", 2),
        steps=101,
        dt_ps=0.005,
        motor_pN_nm=535 * sign,
        forward_rad=[1.0, 0.0],
        backward_rad=[0.5, 1.0],
    )
    entry["gain"][1] = 0.75
    first, last = a.intervals(entry)
    assert first["motor_pN_nm"] == 535 * sign and first["impulse_pN_nm_ps"] == 267.5
    assert last["motor_pN_nm"] == 267.5 * sign and last["duration_ps"] == 0.005
    assert last["positive_eV"] == 0 and last["net_eV"] == -first["net_eV"]
    assert first["positive_eV"] == 2 * first["net_eV"]
    entry["backward_rad"].pop()
    with pytest.raises(ValueError):
        list(a.intervals(entry))


def launch():
    src = source(1)
    src.update(span_angstrom=81.5, axial_angstrom=-5.75)
    src["request"]["start"] = 0
    return src


def test_check_the_fixed_recording(monkeypatch):
    data = dict(
        sparse={"sources": {"reports/startup-signal.json": "known"}},
        signal={"training": list(a.fb.TRAIN), "commands": [0.75] * 168},
    )
    pins = dict(sparse=a.slow.PIN, signal="known")
    monkeypatch.setattr(a.joined, "documents", lambda db, plan: (data, pins))
    assert a.recording(None) == (0.75,) * 168
    pins["signal"] = "other"
    with pytest.raises(ValueError, match="reference"):
        a.recording(None)


def test_no_outcomes_in_settings():
    src = launch()
    base = a.start(0, a.PRACTICE[0], src, src["initial_phase_teeth"])
    assert base == a.start(
        0,
        a.PRACTICE[0],
        dict(src, status="slipped", steps=1, admissible=False),
        src["initial_phase_teeth"],
    )
    assert (base["driver_index"], base["mount"], base["register"]) == (0, 5, 5)
    for field, val in (
        ("span_angstrom", 80.0),
        ("clock", 4),
        ("cold", False),
        ("torque_pn_nm", -535),
        ("driver_inertia_ev_ps2", 0.0),
        ("drag_ev_ps", -0.5),
        ("target_driver_rad_ps", 0.2),
    ):
        with pytest.raises(ValueError):
            a.start(0, a.PRACTICE[0], dict(src, **{field: val}), src["initial_phase_teeth"])


def test_pair_by_case_not_just_method(monkeypatch):
    key = a.PRACTICE[0]
    trial = dict(
        id=0,
        start=0,
        profile="step",
        drawing=key[0],
        position=key[1],
        step=key[2],
        direction=key[3],
        trace_sha256="e" * 64,
    )
    trace = deepcopy(trial)
    monkeypatch.setattr(
        a.joined, "rows", lambda db, name, part: iter([trial if name == "launches" else trace])
    )
    assert next(a.paired(None)) == (trial, trace)
    with pytest.raises(ValueError):
        list(a.paired(None))
    for k, v in (("profile", "live"), ("start", 2), ("step", "1.25fs"), ("trace_sha256", "a" * 64)):
        original = trace[k]
        trace[k] = v
        with pytest.raises(ValueError):
            next(a.paired(None))
        trace[k] = original
