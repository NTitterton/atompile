"""Check the same impulse comparison and torque-weighted travel on the two grids."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_start_angle import complete, launch

from atompile import torque_rise as r


def test_protocol_and_inputs():
    cfg = Path("configs/torque-rise.json").read_bytes()
    assert hashlib.sha256(cfg).hexdigest() == r.PIN
    doc = json.loads(cfg)
    r.validate(doc)
    for name, h in doc["sources"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h
    assert r.ATTEMPTS == 1280
    for k, v in (
        ("primary", r.start.PRIMARY),
        ("matched", "step"),
        ("profiles_ps", {}),
        ("interval_ps", 0.25),
        ("steps_fs", [5]),
        ("duration_ps", 693),
        ("repeats", 0),
    ):
        with pytest.raises(ValueError):
            r.validate({**doc, k: v})


@pytest.mark.parametrize("dt", [0.005, 0.00125])
def test_midpoint_and_total_impulse(dt):
    for name, total in dict(step=672, wait21=651, rise42=651, rise21=661.5, rise84=630).items():
        gains = r.sequence(name)
        assert len(gains) == 1344 and 0 <= min(gains) <= max(gains) == 1
        assert math.fsum(gains) * 0.5 == total
        body = r.pieces(name, dt, int(672 / dt))
        assert r.account(name, dt, int(672 / dt), [[0, 0]] * len(body))[
            "impulse_pN_nm_ps"
        ] == pytest.approx(535 * total)
        if name.startswith("rise"):
            n = 2 * int(name[4:])
            assert len(body) == n + 1
            assert gains[0] == 0.5 / n and gains[n] == 1
            assert all(
                math.isclose(a + b, 1) for a, b in zip(gains[:n], gains[n - 1 :: -1], strict=True)
            )
        a = np.repeat(gains, round(0.5 / dt))
        b = np.concatenate([np.full(j - i, g) for g, i, j in body])
        assert np.array_equal(a, b)
    assert r.sequence("wait21")[:43] == (0.0,) * 42 + (1.0,)
    assert r.pieces("step", dt, 0) == ()


def test_travel_is_weighted_even_if_direction_reverses():
    cfg = r.pieces("rise42", 0.005, 141)
    assert cfg == ((0.25 / 42, 0, 100), (0.75 / 42, 100, 141))
    g = r.MOTOR / r.EV
    q = r.account("rise42", 0.005, 141, [[0.025, 0.005], [0.010, 0.030]])
    assert q["advance_rad"] == pytest.approx(0)
    assert q["input_eV"] == pytest.approx(g * (0.25 * 0.020 - 0.75 * 0.02) / 42)
    assert q["positive_eV"] == pytest.approx(g * (0.25 * 0.025 + 0.75 * 0.010) / 42)
    assert q["impulse_pN_nm_ps"] == pytest.approx(0.005 * r.MOTOR * (0.25 * 100 + 0.75 * 41) / 42)
    with pytest.raises(ValueError):
        r.account("step", 0.005, 100, [])
    for invalid in (-0.3, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            r.account("step", 0.005, 100, [[0, invalid]])
    for key, dt, steps in (
        ("later", 0.005, 100),
        ("step", 0.01, 10),
        ("step", 0.005, 134401),
        ("step", 0.005, -1),
    ):
        with pytest.raises(ValueError):
            r.pieces(key, dt, steps)


def test_pair_starts_and_keep_remaining_96():
    original, base = complete()
    recipes = {k: deepcopy(base["unloaded"]) for k in r.PROFILES}
    p, q = r.motion.PANELS
    k = (0, "torque", r.COLD[1])
    original[p][k] = recipes["step"][p][k] = recipes["wait21"][p][k] = launch(False)
    k2 = (1, "torque", r.COLD[0])
    recipes["rise42"][q][k2] = launch(False)
    stats = r.grade(original, recipes)
    assert stats["equal_impulse"]["gained"] == [list(k)]
    assert stats["equal_impulse"]["lost"] == [list(k2)]
    assert stats["equal_impulse"]["matched"] == 30
    assert stats["methods"]["rise42"]["passing"] == 127
    assert stats["methods"]["rise42"]["two_way"] == [0, *range(2, 16)]
    assert stats["methods"]["rise21"]["qualifies"]
    original[q][0, "speed", r.COLD[0]] = launch(False)
    assert not r.grade(original, recipes)["methods"]["rise21"]["qualifies"]
    broken = deepcopy(recipes)
    broken["step"][p][k] = launch()
    with pytest.raises(ValueError, match="Original"):
        r.grade(original, broken)
    del recipes["wait21"][q][k2]
    with pytest.raises(ValueError, match="Incomplete"):
        r.grade(original, recipes)
