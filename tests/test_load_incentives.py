"""Exercise exact and constant best responses and the paired swaps."""

import json

import numpy as np
import pytest

from atompile import load_incentives as r


def test_no_strategic_signal():
    extras = np.broadcast_to(np.arange(5, dtype=float)[:, None], (5, 8))
    q = np.zeros_like(extras)
    stats = r.audit(extras, q, np.zeros(5, dtype=int), [0] * 5)
    assert stats["flat"] == 5
    assert stats["hard"]["learned"]["hits"] == 5
    assert stats["mixed"]["learned"]["objective"] == pytest.approx(2)
    assert stats["benefit_over_swap"]["all"] == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="partner"):
        r.audit(extras, q, np.zeros(5, dtype=int), range(5))


def test_analytic_counterplay():
    extra = 30 * (1 - np.eye(8))
    matched = -extra / r.TEMPERATURE
    audit = r.audit(extra, matched, np.arange(8), [0] * 4 + [1] * 4)
    skill = audit["mixed"]
    assert skill["learned"]["gap"] == pytest.approx(0, abs=1e-10)
    assert skill["uniform"]["objective"] == pytest.approx(26.25)
    assert skill["constant"]["objective"] == pytest.approx(26.25)
    assert skill["learned"]["objective"] == pytest.approx(-7.5 * np.log((1 + 7 * np.exp(-4)) / 8))
    assert audit["hard"]["incumbent"]["hits"] == 8
    assert audit["hard"]["constant"]["hits"] == 1
    assert audit["benefit_over_swap"]["same_register_and_band"] > 20
    wrong = r.audit(extra, np.roll(matched, 1, axis=0), np.arange(8), [0] * 8)
    assert wrong["gain_vs_constant"] < 0
    assert wrong["benefit_over_swap"]["all"] < 0
    q = np.ones_like(extra)
    q[:, 7] = 5
    fixed = r.audit(extra, q, np.arange(8), [0] * 8)
    assert fixed["benefit_over_swap"]["all"] == pytest.approx(0, abs=1e-10)
    assert fixed["hard"]["learned"]["frequency"] == [0] * 7 + [8]


def test_capped_payoff_and_numerical_safety():
    denom = r.g.c.DENOM
    data = np.full((2, 432, 8), 100 * denom, dtype=np.int64)
    data[0, 5] = np.array([104, 0, 0, 0, 0, 0, 0, 110]) * denom
    gain, extra = r.graded(data, np.array([120, 90]) * denom, denom)
    np.testing.assert_array_equal(extra[0, 5], [3, 5, 5, 5, 5, 5, 5, 0])
    assert gain[0, 5] == 10 and gain[1].max() == 0
    assert extra[1].max() == 0
    other = np.full((2, 8), 35000000.0)
    other[0, 6] = 0
    best = r.response(other)
    assert np.isfinite(best).all()
    assert np.exp(best[0, 6]) == 1
    with pytest.raises(ValueError):
        r.response(-other)


def test_game_reorders_physical_costs_and_penalties():
    p = r.tables.q.Feedback("0" * 16, 1, np.full((16, 4, 8), 30 * r.g.c.DENOM, dtype=np.int64))
    words = r.g.catalog(p.draft)
    start = r.g.KNOWN + r.g.order(p)[1][0]
    blocked = {int(words[start] @ r.tables.q.WEIGHTS)}
    levels, bad = r.g.guess(p, blocked)
    levels[r.g.KNOWN + r.g.order(p)[1][1]] = 0
    pack = [r.tables.prior.Round(i, p, 0, (levels, bad)) for i in (0, 1)]
    game = r.game(pack)
    assert game[0][0, 0] == r.g.FLOOR and game[1][0, 1] == 30
    base = np.zeros((2, 440), dtype=np.float32)
    answer = r.paired(base, base[:, :432], base[:, 432:], game, [0, 0])
    assert answer["expected_gain"] == pytest.approx(30 / (431 + np.exp(r.g.FLOOR)))
    assert answer["flat"] == 2
    with pytest.raises(ValueError):
        r.game(pack[::-1])


@pytest.mark.parametrize(("part", "n", "k"), [("training", 1024, 2), ("test", 960, 4)])
def test_released_records(part, n, k):
    from pathlib import Path

    path = Path(f"reports/load-incentives-{part}.json")
    if not path.exists():
        pytest.skip("Waiting for the response records")
    actual = json.loads(path.read_bytes())
    assert actual["temperature"] == r.TEMPERATURE
    assert len(actual["results"]) == k
    for groups in actual["results"].values():
        assert set(groups) == set(map(str, r.g.game.SEEDS))
        for stats in groups.values():
            assert stats["rows"] == n
            assert stats["mixed"]["learned"]["gap"] >= 0
            assert stats["mixed"]["constant"]["gap"] >= 0
