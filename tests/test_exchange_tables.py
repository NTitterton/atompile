"""The game accepts only listed pairs and rewards the chosen physical move."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import exchange_tables as d


def inputs():
    key = "4" * 64
    raw = [
        [-1, [0, 1], 5, 21, 0, 500],
        [-1, [1, 2], 20, 23, 10, 240],
        [1, [3, 4], 120, 24, -10, 275],
    ]
    chains = sorted(raw, key=lambda q: d.api.order(key, *q[:2]))
    i, j, k = [chains.index(v) for v in raw]
    row = dict(id="sample", parent=key, screen="BB++", chains=chains, pairs=[[i, k], [j, k]])
    values = np.array([[-1000] + [1000] * 7 + [2000] * 8, [d.t.FAILED] * 16], np.int64)
    return row, values


def test_exchange_and_order():
    row, y = inputs()
    game = d.Game(row, y)
    y.fill(1)
    row["pairs"].reverse()
    other = game.row
    other["pairs"].clear()
    with pytest.raises(ValueError):
        game.gains.flags.writeable = True
    with pytest.raises(ValueError):
        game.select(["1", "2", "3"])
    with pytest.raises(ValueError):
        game.gains[0, 0] = 0
    text, pairs = game.request()
    back, opposite = game.request("reverse")
    assert text != back and text.startswith(d.prompts.INSTRUCTION)
    np.testing.assert_array_equal(pairs, 2 - opposite)
    x = np.zeros(3)
    x[pairs[1, 0]] = 1.0
    assert game.select(x) == game.select(x[::-1], "reverse") == 1
    assert game.select(np.zeros(3)) == 0
    out = game.play(0, 1)
    assert out["remove"] == (0, 1) and out["fill"] == (3, 4)
    assert out["minimum"] == pytest.approx(-1 / 3) and out["designer"] == out["tester"] == 0
    assert not out["passed"] and not out["failed"]
    assert game.play(0, 0, shifted=True)["designer"] == 0.5
    assert game.play(0, 0, shifted=True)["passed"]
    assert game.play(1, 1)["failed"] and game.play(1, 1)["designer"] == -1
    assert d.api.edit(game.row, 0, [3, 4]) == [0, 1]
    for mode in (False, True):
        aim = d.t.game(game.gains, mode)
        for m in range(2):
            for s in range(8):
                q = game.play(m, s, shifted=mode)
                assert q["designer"] == aim[m, s] == -q["tester"]


@pytest.mark.parametrize(
    "which",
    ["move", "wrong_type", "sector", "angle", "empty", "nan", "missing", "unknown", "bad_gain"],
)
def test_wrong_inputs(which):
    r, y = inputs()
    g = d.Game(r, y)
    with pytest.raises(ValueError):
        if which == "move":
            g.play(-1, 5)
        elif which == "wrong_type":
            g.play(0, True)
        elif which == "sector":
            g.play(0, 8)
        elif which == "angle":
            g.play(0, 1, shifted=1)
        elif which == "empty":
            d.Game(dict(r, chains=[], pairs=[], screen="B"), np.zeros((0, 16), np.int64))
        elif which == "nan":
            g.select([0, 0, np.nan])
        elif which == "missing":
            g.select([0, 1])
        elif which == "unknown":
            g.request("shift")
        elif which == "bad_gain":
            y[-1, -1] = 99
            d.Game(r, y)


def test_reading_identity():
    r, y = inputs()
    row = dict(r, carbon_sha256=r["parent"])
    info = dict(
        id=r["id"],
        moves=2,
        parent=r["parent"],
        failed=[[1, "stopped"]],
        raw=d.hashlib.sha256(y.astype("<i8").tobytes()).hexdigest(),
    )
    stored = dict(
        id=r["id"],
        parent=r["parent"],
        gains_ppm=y.tolist(),
        details_json=d.api.canonical(info).decode(),
    )
    note, response = d.response(row, stored)
    assert info == note
    np.testing.assert_array_equal(y, response)
    changes = [
        dict(stored, id="other"),
        dict(stored, parent="3" * 64),
        dict(stored, details_json=stored["details_json"] + " "),
    ]
    corrupt = deepcopy(stored)
    corrupt["gains_ppm"][0][4] += 1
    for change in [*changes, corrupt]:
        with pytest.raises(ValueError):
            d.response(row, change)
    empty = dict(row, pairs=[])
    with pytest.raises(ValueError):
        d.response(empty, stored)
    assert d.response(empty, dict(stored, gains_ppm=[], details_json=None)) == (None, None)
