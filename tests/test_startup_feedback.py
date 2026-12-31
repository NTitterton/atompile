"""The controller may reduce forward torque during startup, never increase or reverse it."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from test_start_angle import complete, launch

from atompile import startup_feedback as r


def test_protocol():
    doc = Path("configs/startup-feedback.json").read_bytes()
    assert hashlib.sha256(doc).hexdigest() == r.PIN
    rule = json.loads(doc)
    r.validate(rule)
    for key, value in rule["sources"].items():
        assert hashlib.sha256(Path(key).read_bytes()).hexdigest() == value
    assert r.ATTEMPTS == 960
    for k, v in (
        ("primary", r.TRAIN[0]),
        ("development_start", list(r.TRAIN[:3]) + [r.COLD[0]]),
        ("relative", 0.5),
        ("feedback_ps", 126),
        ("interval_ps", 1),
        ("drawings", list(r.start.NAMES)),
        ("steps_fs", [5]),
        ("motor_pN_nm", 750),
        ("primary_contrast", ["frozen", "step"]),
        ("repeats", 0),
    ):
        with pytest.raises(ValueError):
            r.validate({**rule, k: v})


def test_readings_and_limits():
    for u, v in ((1, 1), (0, 0), (-0.2, 0.4), (2, 3)):
        assert r.command(u, v) == r.CAP
    assert r.command(1.5, 0.5) == r.command(2.1, -0.6) == 0
    assert r.command(0.5, 0.2) / r.CAP == pytest.approx(0.7)
    for x in (math.inf, math.nan, False, "speed"):
        with pytest.raises(ValueError):
            r.command(1, x)


def example_signal():
    return [r.CAP, 0, 0.75, 0.25] * 42


def test_calibration_commands():
    ex = example_signal()
    assert len(ex) == r.SAMPLES == 168
    target = math.fsum(ex)
    for name in ("mean", "frozen", "reversed"):
        tape = r.fixed(name, ex)
        assert math.fsum(tape) == pytest.approx(target)
    assert r.fixed("frozen", ex)[-1] == r.fixed("reversed", ex)[0] == 0.25
    assert r.fixed("mean", ex) == (0.625,) * 168
    assert r.fixed("live", None) is None
    assert r.fixed("step", ex) == (r.CAP,) * 168
    for tape in (ex[1:], [math.nan] + ex[1:], [False] + ex[1:], [1.6] + ex[1:], [-1] + ex[1:]):
        with pytest.raises(ValueError):
            r.fixed("frozen", tape)
    with pytest.raises(ValueError):
        r.fixed("padded", ex)


@pytest.mark.parametrize("dt", [0.005, 0.00125])
def test_charge_work_including_partial_and_reversed_motion(dt):
    n = round(672 / dt)
    stride = round(0.5 / dt)
    blocks = r.blocks(dt, n)
    assert len(blocks) == 169 and blocks[0] == (0, stride)
    assert blocks[-1] == (168 * stride, n)
    # Input advances 3 rad and retreats 2 rad during the first command.
    # It goes forward another radian at half torque. Stop 1 step into this command.
    row = [[0, 0, 1.5, 3, 2], [0.75, 0.25, 0.75, 1, 0]]
    accounts = r.account("live", None, dt, stride + 1, row)
    assert accounts["positive_eV"] == pytest.approx(r.MOTOR / r.EV * 3.5)
    assert accounts["input_eV"] == pytest.approx(r.MOTOR / r.EV * 1.5)
    assert accounts["advance_rad"] == 2
    assert accounts["impulse_pN_nm_ps"] == pytest.approx(r.MOTOR * (0.5 + dt / 2))
    for index, x in ((0, 0.95), (1, 0.4), (2, 0.85), (3, -1), (4, True)):
        wrong = deepcopy(row)
        wrong[1][index] = x
        with pytest.raises(ValueError):
            r.account("live", None, dt, stride + 1, wrong)
    with pytest.raises(ValueError):
        r.account("live", None, dt, stride, row)
    with pytest.raises(ValueError):
        r.account("frozen", example_signal(), dt, stride + 1, row)
    rest = row + [[0.5, 0.5, 1.5, 0, 0] for _ in range(167)]
    rest[-1] = [1.0, 0.0, 1.5, 0, 0]
    r.account("live", None, dt, n, rest)
    rest[-1][2] = 0
    with pytest.raises(ValueError):
        r.account("live", None, dt, n, rest)


def test_broken_grid():
    for p in ((0.005, True), (0.01, 4), (0.005, 134401), (0.00125, -1), (0.005, 0)):
        with pytest.raises(ValueError):
            r.blocks(*p)


def test_pair_starts_and_keep_remaining_96():
    original, base = complete()
    recipes = {k: deepcopy(base["unloaded"]) for k in r.PROFILES}
    p, q = r.motion.PANELS
    k = (0, "torque", r.COLD[1])
    original[p][k] = recipes["step"][p][k] = recipes["frozen"][p][k] = launch(False)
    k2 = (1, "torque", r.COLD[0])
    recipes["live"][q][k2] = launch(False)
    stats = r.grade(original, recipes)
    assert stats["live_vs_frozen"]["gained"] == [list(k)]
    assert stats["live_vs_frozen"]["lost"] == [list(k2)]
    assert stats["live_vs_frozen"]["matched"] == 30
    assert stats["methods"]["live"]["passing"] == 127
    assert stats["methods"]["live"]["two_way"] == [0, *range(2, 16)]
    assert stats["methods"]["reversed"]["qualifies"]
    original[q][0, "speed", r.COLD[0]] = launch(False)
    assert not r.grade(original, recipes)["methods"]["reversed"]["qualifies"]
    broken = deepcopy(recipes)
    broken["step"][p][k] = launch()
    with pytest.raises(ValueError, match="Original"):
        r.grade(original, broken)
    del recipes["frozen"][q][k2]
    with pytest.raises(ValueError, match="Incomplete"):
        r.grade(original, recipes)
