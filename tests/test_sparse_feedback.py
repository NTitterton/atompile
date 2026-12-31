"""Verify the timing of updates and information supplied to the motor."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from test_start_angle import complete, launch

from atompile import sparse_feedback as r


def test_protocol():
    doc = Path("configs/sparse-feedback.json").read_bytes()
    assert hashlib.sha256(doc).hexdigest() == r.PIN
    rule = json.loads(doc)
    r.validate(rule)
    for key, value in rule["sources"].items():
        assert hashlib.sha256(Path(key).read_bytes()).hexdigest() == value
    assert r.ATTEMPTS == 2112
    for k, v in (
        ("primary", r.fb.TRAIN[0]),
        ("controls", list(reversed(r.CONTROLS))),
        ("intervals_ps", [1, 2, 3, 6, 12]),
        ("feedback_ps", 126),
        ("report_interval_ps", 1),
        ("drawings", list(r.fb.start.NAMES)),
        ("steps_fs", [5]),
        ("motor_pN_nm", 750),
        ("primary_contrast", ["frozen", "step"]),
        ("repeats", 0),
    ):
        with pytest.raises(ValueError):
            r.validate({**rule, k: v})


@pytest.mark.parametrize("name", r.PROFILES)
def test_updates(name):
    period = r.width(name)
    assert r.fb.SAMPLES % period == 0
    signal = [r.fb.CAP] * r.fb.SAMPLES
    travel = [[0.0, 0.0, r.fb.CAP, 0, 0] for _ in signal]
    assert r.scheduled(name, signal, travel) == tuple(signal)
    travel[1][0] = 10.0
    assert r.scheduled(name, signal, travel) == tuple(signal)
    travel[1][2] -= 1e-14
    with pytest.raises(ValueError, match="between"):
        r.scheduled(name, signal, travel)
    travel[1][2] = r.fb.CAP
    travel[period][2] = 0.0
    with pytest.raises(ValueError, match="command"):
        r.scheduled(name, signal, travel)
    assert r.scheduled(name, signal, travel[:1]) == tuple(signal)


def test_six_new_readings():
    assert r.width("every12") == 24
    assert [j * r.fb.INTERVAL for j in range(24, 168, 24)] == [12, 24, 36, 48, 60, 72]
    signal = [0] * r.fb.SAMPLES
    for name, expected in (
        ("every12", [1.5, 1.125, 1.5]),
        ("driver12", [1.5, 0.375, 1.5]),
        ("delayed12", [1.5, 1.5, 1.125]),
        ("clock12", [0, 0, 0]),
    ):
        rows = [[0.0, 0.0, g, 0.2, 0.0] for g in expected for _ in range(24)]
        rows[24][:2] = [0.75, 0.5]
        rows[27][:2] = [0.1, -1.0]
        assert list(r.scheduled(name, signal, rows)[:72:24]) == expected
        if name == "driver12":
            rows[24][1] = 1.0
            assert list(r.scheduled(name, signal, rows)[:72:24]) == expected
        if name == "delayed12":
            rows[24][1] = 0
            assert list(r.scheduled(name, signal, rows[:48])[:48:24]) == expected[:2]
            with pytest.raises(ValueError):
                r.scheduled(name, signal, rows)


def test_development_means_preserve_impulse():
    signal = [i / 112 for i in range(168)]
    tape = r.clock(signal)
    assert len(tape) == 7 and tape[0] == math.fsum(signal[:24]) / 24
    assert math.isclose(math.fsum(tape) * 24, math.fsum(signal))
    with pytest.raises(ValueError):
        r.clock(signal[:-1])
    with pytest.raises(ValueError):
        r.width("every10")
    with pytest.raises(ValueError):
        r.response("clock12", (0, 0), (0, 0))
    with pytest.raises(ValueError):
        r.scheduled("every12", signal, [[0.0, math.inf, 1.5, 0, 0]])


def test_pass_both_steps_without_monotonicity():
    original, base = complete()
    rows = {k: deepcopy(base["unloaded"]) for k in ("step", "live", *r.PROFILES)}
    p, q = r.fb.motion.PANELS
    key = 0, "torque", r.fb.COLD[1]
    original[p][key] = rows["step"][p][key] = launch(False)
    rows["every12"][q][key] = launch(False)
    table = r.grade(original, rows)
    assert not table["retains_all"]
    assert table["complete_intervals_ps"] == [1, 2, 3, 6, 21, 28, 42]
    assert table["methods"]["every12"]["passing"] == 127
    assert table["methods"]["every12"]["floor_pN_nm"] is None
    assert table["versus_live"]["every12"]["lost"] == [list(key)]
    assert table["versus_step"]["every1"]["gained"] == [list(key)]
    rows["live"][p][key] = launch(False)
    with pytest.raises(ValueError, match="fast"):
        r.grade(original, rows)
    rows["step"][p][key] = launch(True)
    with pytest.raises(ValueError, match="reference"):
        r.grade(original, rows)
    del rows["live"]
    with pytest.raises(ValueError, match="controls"):
        r.grade(original, rows)
