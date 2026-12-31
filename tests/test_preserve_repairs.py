"""The designer must repair at least one start without breaking any previous pass."""

import numpy as np
import pytest

from atompile import preserve_repairs as a
from examples.benchmark import preserve_play

WORD = "1032101131332213"


def measurement(x):
    return a.s.Outcome(x, 0, "b" * 64)


def sample():
    return a.Game(0, WORD, tuple(map(measurement, [1, 3, 6, 0] + [1] * 45)))


def test_success_and_rejection():
    game = sample()
    assert game.task == dict(id="preserve.0000", prompt=preserve_play.prompt(WORD, 1))
    assert "no 1 becomes a 0" in game.task["prompt"]
    assert "Increase total passes" in a.request(0, WORD, measurement(1))["prompt"]
    assert "Allow no losses" in a.request(0, WORD, measurement(1))["explicit"]
    ok = game.play(0)
    assert ok["accepted"] and ok["installed"] == ok["word"] == "0032101131332213"
    assert ok["gained_codes"] == [1] and not ok["lost_codes"]
    risk = game.play(1)
    assert risk["net"] == 1 and not risk["accepted"] and risk["installed"] == WORD
    assert risk["gained_codes"] == [1, 2] and risk["lost_codes"] == [0]
    assert not game.play(3)["accepted"] and game.play(3)["net"] == 0
    matrix = game.payoff()
    assert matrix.shape == (48, 8)
    assert np.all(matrix[0] == 1) and np.all(matrix[1:, 1:] == 0)
    assert matrix[1, 0] == matrix[2, 0] == -0.5
    for case in (-1, False, 48, "0", np.int64(4)):
        with pytest.raises(ValueError):
            game.play(case)


def test_start_flags_cross_boundaries():
    flag = 1 << 127
    board = [flag, flag | 1, 1] + [flag] * 46
    game = a.Game(19, WORD, tuple(map(measurement, board)))
    assert game.play(0)["gained_codes"] == [0]
    assert game.play(1)["lost_codes"] == [127]
    assert game.payoff()[1].tolist() == [0] * 7 + [-0.5]
    raw = list(a.trials(19, WORD, game.measurements))
    assert raw[0]["action"] == raw[0]["tooth"] == raw[0]["cut"] == -1
    assert raw[0]["passed"] == "8" + "0" * 31
    assert raw[1]["wins"] == 1 and raw[2]["wins"] == 0
    assert len({r["word"] for r in raw}) == 49


def test_sizes():
    dims = a.sizes(7, 7904)
    assert dims["rotors"] == {"geometry": 8}
    assert dims["launches"]["direct"] == 1792
    assert dims["trials"]["test"] == 100352
    assert dims["refinements"]["proposed"] == 15808
    assert sum(dims["predictions"].values()) == 106496
    assert sum(dims["decisions"].values()) == 50 * a.N
    for n, f in ((3, 4100), (11, 4200), (7, 2048), (7, 4095), (7, 10241), (7, 9000.0)):
        with pytest.raises(ValueError):
            a.sizes(n, f)


def test_incomplete():
    for bad in (-1, 2048, True, None):
        with pytest.raises(ValueError):
            a.number(bad)
    for moves in ([0] * 2047, [1] * 2049, [False] * 2048, [0] * 2047 + [48], None):
        with pytest.raises(ValueError):
            a.submit(None, moves)
    with pytest.raises(ValueError):
        a.Game(0, WORD, ())
    with pytest.raises(ValueError):
        a.Game(0, "x" * 16, (measurement(0),) * 49)
    with pytest.raises(ValueError):
        a.decisions("shifted", {})
    with pytest.raises(ValueError):
        a.readout(None, case="swap_model")


def test_inconsistent_details(monkeypatch):
    monkeypatch.setattr(a, "N", 1)
    game = sample()
    data = {
        "questions": [game.task],
        "requests": [a.request(0, WORD, measurement(1))],
        "trials": list(a.trials(0, WORD, game.measurements)),
    }
    monkeypatch.setattr(a.joined, "rows", lambda db, k, split: iter(data[k]))
    assert a.ask(None) == game.task
    assert list(a.games(None)) == [game]
    assert a.submit(None, [0])["summary"]["wins"] == 1
    assert a.submit(None, [1])["summary"]["improved_but_broke"] == 1
    data["trials"][1]["protected"] = 0
    with pytest.raises(ValueError):
        list(a.games(None))
    data["requests"][0]["prompt"] = "Changed"
    with pytest.raises(ValueError):
        list(a.observations(None))
