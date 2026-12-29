"""The public pattern game preserves raw ticks, action order and exact sums."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import pattern_tables as api

g, c = api.game, api.c


@pytest.fixture
def game():
    blocked = g.balance(json.loads(Path("reports/pattern-inputs.json").read_bytes())["drift_ids"])
    sites = ((0, 1, 2, 15), (12,), (), (0, 15)) * 64
    values = np.arange(sum(4 ** len(t) for t in sites) * 38, dtype="<i4").reshape(-1, 38)
    values[0, :2] = [c.encode("no seat"), c.CLIP + 1]
    return api.Match("train", 0, c.Panel("train", sites, values), blocked)


def test_one_move_and_population(game):
    assert len(api.COUNTS["games"]) == 2
    assert len(list(api.questions("train"))) == 1024
    assert len(list(api.questions("test"))) == 480
    assert game.observe(15).loads[-1] == -1150
    words = ["0" * 16, "1122033002310202", "3" * 16, g.name(min(game.blocked))]
    for band in (0, 15):
        expected = np.array([game.evaluate(band, w)["cost"] for w in words])
        assert expected.shape == (4, 8) and expected.dtype == np.int64
        assert np.array_equal(game.all_costs(band, words), expected)
        assert game.play(band, words[-1], 7)["illegal"]
        for word in words:
            for i in (0, 1, 7):
                r = game.play(band, word, i)
                assert r["cost"] == game.evaluate(band, word)["cost"][i] / c.DENOM
                assert r["designer"] == -r["tester"] == -r["cost"] / 40000
    assert game.play(0, words[0], 0)["missed"] == 1
    assert game.play(0, words[0], 1)["clipped"] == 1
    assert game.evaluate(0, words[0])["unclipped"][0] is None


@pytest.mark.parametrize(
    "part,site,index,bad",
    [("test", 0, 0, []), ("train", -1, 16, ["222"]), ("train", 64, False, ["bad"])],
)
def test_bad_inputs(game, part, site, index, bad):
    with pytest.raises(ValueError):
        api.Match(part, site, game.readings, game.blocked)
    if part == "train":
        with pytest.raises(ValueError):
            game.observe(index)
    with pytest.raises(ValueError):
        game.all_costs(0, bad)
    with pytest.raises(ValueError):
        game.play(0, "0" * 16, True)
    with pytest.raises(ValueError):
        api.Match("train", 0, game.readings, frozenset())


def test_controls():
    for part, n in api.GAMES.items():
        qs = list(api.questions(part))
        for i in (0, n - 1):
            q = api.request(part, i)
            assert (qs[i]["site"], qs[i]["band"]) == divmod(i, g.BANDS[part])
            assert q.loads == tuple(qs[i]["loads"])
            assert q.span == qs[i]["span_mA"]
            assert q.phase == qs[i]["phase_32"]
    with pytest.raises(ValueError):
        api.evidence(sha256="unknown")
