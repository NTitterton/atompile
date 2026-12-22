import importlib
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import joint_motion as jm


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("joint_screen")


def test_forecast_grid_keeps_a_common_installation(script):
    ok = np.zeros((2, 2, 3, 4), bool)
    ok[0, 0, 1, :] = True
    ok[0, 1, 2, :] = True
    ok[1, :, 0, :2] = True
    ok[1, :, 1, 2:] = True
    value = 0.7 * ok
    positions = np.array([[0, 2], [2, 2]])
    report = script.overview(ok, value, positions)
    assert report["options"] == 12 and report["all_pass"] == 2
    assert report["any_in_grid"] == report["any_proposed"] == report["all_pass_proposed"] == 1
    assert report["score_best_estimate"] == pytest.approx(0.4375)
    assert report["score_best_proposal"] == pytest.approx(0.35)
    assert report["no_predicted_pass_among_proposals"] == 1
    assert report["all_failed_estimates"] == 0
    wrong = value.copy()
    wrong[~ok] = 0.2
    with pytest.raises(ValueError):
        script.overview(ok, wrong, positions)
    with pytest.raises(ValueError):
        script.overview(ok, value, positions - 1)


def test_right_request_wrong_choice(script):
    a = np.zeros((3, 2, 4), bool)
    a[0, 0] = a[1, 1] = a[2, 0] = True
    b = a.copy()
    b[0, 0] = False
    b[0, 1] = True
    b[2, 0, 2] = False
    result = script.contrast((a, 0.6 * a), (b, 0.7 * b))
    assert result["availability"] == dict(n=3, both=2, predicted_only=1, observed_only=0, neither=0)
    assert result["correctly_identified"] == 1
    assert result["assemblies"]["both"] == 1
    assert result["launches"] == dict(n=24, both=7, predicted_only=5, observed_only=4, neither=8)
    assert result["by_condition"][jm.ta.CASES[2]]["predicted_only"] == 2
    assert result["common_delivery"]["bias"] == pytest.approx(-0.1)


def test_look_up_selected_code_for_each_drawing(script):
    records, _ = jm.questions()
    inputs = records[:3]
    raw = jm.fast_command.grid().data[jm.PAIR_INDEX]
    fake = jm.Bank(np.repeat(raw[None], jm.joint.N, axis=0))
    book = [dict(codes=list(jm.ta.CODES[k : k + jm.joint.N])) for k in range(3)]
    ok, x, moves = script.predictions(fake, inputs, book)
    assert ok.shape == x.shape == (3, 15, 75, 4)
    np.testing.assert_array_equal(moves[1], np.arange(1, 16))
    np.testing.assert_array_equal(ok[:, 1], ok[:, -1])
    np.testing.assert_array_equal(x[:, 0], x[:, 2])
    assert len(set(sum(script.groups().values(), ()))) == 15
