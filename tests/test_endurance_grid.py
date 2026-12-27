"""Match the floating-point order of the dynamics code on long cold starts."""

import copy
import math

import pytest

from nanollm.rival import archive, endurance, game, league
from nanollm.rival import evaluation as ev
from nanollm.workshop import permanent


def test_grid_differences_are_only_last_bits_on_fixed_draws():
    mode = game.settings()["endurance"]
    for cases, affected in [
        (game.panel("endurance"), [1, 9, 11, 29]),
        (permanent.draws("endurance", []), [10, 20, 28]),
    ]:
        found = []
        for i, s in enumerate(cases):
            pitch = s.trials()[2]["pitch_ps"]
            a, b = endurance.grid(pitch, True, mode)
            if a != b:
                assert abs(a - b) == math.ulp(a)
                found.append(i)
            assert len(set(endurance.grid(pitch, False, mode))) == 1
        assert found == affected


def test_different_number_of_steps_is_not_roundoff():
    p = 37.11442855377401
    with pytest.raises(ValueError, match="step count"):
        endurance.grid(p, True, dict(pitches=48, dt=(p * 48 + 0.5 * p) / 360010))


def test_save_offline_replay_and_exact_interval(tmp_path):
    g = game.openings()[1]
    s = game.panel("endurance")[1]
    spec = (dict(stage="endurance"), [g], [s])
    mode = game.settings()["endurance"]
    path = ev.record_path(tmp_path / "endurance", 0)
    endurance.assess(tmp_path, "endurance", spec, 2)
    raw = league.restore(path)
    assert "grid_check" in raw
    records, _ = endurance.read(tmp_path, "endurance", spec)
    rows = records[0][0]
    cold = rows[2]
    actual, old = endurance.grid(s.trials()[2]["pitch_ps"], True, mode)
    assert cold["status"] != "unseated"
    assert cold["dt_ps"] == actual != old
    with pytest.raises(ValueError, match="Different installation"):
        game.check(g, s, mode, rows)
    stored = list(archive.launches("example", 0, g, s, rows, mode))
    assert stored[2]["dt_ps"] == actual
    endurance.assess(tmp_path, "endurance", spec, 1, verify_only=True)
    assert league.restore(path) == raw
    assert rows == raw["outcomes"][0]
    for key, value in [
        ("dt_ps", old),
        ("dt_ps", math.nextafter(actual, 0.0)),
        ("elapsed_ps", cold["elapsed_ps"] + 1.0),
        ("load_pn_nm", 0.0),
        ("credit", 2.0),
    ]:
        altered = copy.deepcopy(rows)
        altered[2][key] = value
        with pytest.raises(ValueError):
            endurance.check(g, s, mode, altered)
    with pytest.raises(ValueError, match="Changed endurance"):
        endurance.verify(dict(raw, grid_check="stale"), raw["panel"], [g], s, mode, 0)
    with pytest.raises(ValueError, match="Missing endurance"):
        endurance.verify(dict(raw, outcomes=[]), raw["panel"], [g], s, mode, 0)
