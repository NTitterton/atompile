"""Blind cases for the paired support comparison. No force simulation is required."""

import numpy as np
import pytest

from atompile import support_results as s
from atompile.fetch import digest

g, p = s.g, s.p


def pair():
    menus = []
    labels = []
    for i in range(4):
        code = f"test-{i // 2:03d}-{i % 2}"
        menus.append(dict(id=code, removed=[0, 1, 2, i + 4, 15], menu=[25, 9, 20, 6]))
        # Optimal repairs differ on the first pair. All scores tie in the last layout.
        values = [[1, -2, -4, -8], [-3, 2, -4, -8], [2, 1, 2, -8], [-10] * 4][i]
        margins = [
            [p.SCALE * v, p.SCALE * v, p.SCALE * (v + 1), p.SCALE * (v + 2)]
            if v > -10
            else [p.FLOOR] * 4
            for v in values
        ]
        labels.append(dict(id=code, margins=margins))
    repair = {name: [25, 25, 25, 25] for name in g.DESIGN}
    repair["league"] = [25, 9, 20, 25]
    axes = {name: [[0] * 4 for _ in menus] for name in g.CHALLENGE}
    axes["league"] = [[2] * 4 for _ in menus]
    decisions = dict(order=[m["id"] for m in menus], restoration=repair, diameter=axes)
    return menus, labels, decisions, dict(bootstrap=dict(n=1000, seed=48))


def test_compare_drawings():
    data = pair()
    scored = s.grade(*data)
    assert scored["shared_best"] == [False, True]
    assert scored["primary"]["interval95_mdeg"] == [0.0, 2.5]
    assert scored["primary"]["mean_mdeg"] == 1.25
    assert scored["primary"]["better"] == 1
    assert scored["primary"]["tied"] == 3
    assert scored["primary"]["worse"] == 0
    whole = scored["by_pair"]["all"]
    assert whole["hindsight"] == dict(
        best_common_mdeg=-2.0,
        independent_gain_mdeg=0.75,
        independent_gain_pairs=1,
        both_possible=1,
        both_possible_with_same_repair=0,
    )
    assert whole["tied_best"] == 2
    assert whole["solvable"] == 3
    assert whole["repairs_in_band"] == 5
    assert whole["tied_axes"] == 16
    league = whole["repair"]["league"]
    assert league["optimal"] == 4
    assert league["in_band"] == 3
    assert league["regret_mdeg"] == 0
    assert league["mean_mdeg"] == -1.25
    assert league["swap_delta_mdeg"] == 2
    assert league["pair_changes"] == 2
    assert league["both_optimal"] == 2
    assert whole["repair"]["uniform"]["optimal"] == 2
    assert whole["repair"]["uniform"]["in_band"] == 1.25
    assert whole["repair"]["uniform"]["swap_delta_mdeg"] == 0.0
    assert whole["repair"]["gain"]["pair_changes"] == 0
    assert whole["repair"]["gain"]["swap_delta_mdeg"] == 0.0
    assert whole["direction"]["uniform"]["hit"] == 10
    assert whole["direction"]["league"]["hit"] == 4
    assert whole["direction"]["league"]["extra_mdeg"] == 0.75
    assert whole["direction"]["mode"]["hit"] == 16
    assert whole["direction"]["mode"]["extra_mdeg"] == 0
    assert scored["by_pair"]["different_best"]["repair"]["league"]["swap_delta_mdeg"] == 4
    assert scored["by_pair"]["shared_best"]["repair"]["league"]["swap_delta_mdeg"] == 0


def test_no_switch_needed():
    menus, truth, dec, cfg = pair()
    truth[0]["margins"] = truth[1]["margins"]
    result = s.grade(menus, truth, dec, cfg)
    assert result["shared_best"] == [True] * 2
    assert result["by_pair"]["different_best"] is None
    assert result["by_pair"]["shared_best"] == result["by_pair"]["all"]


def test_hindsight():
    rng = np.random.default_rng(8129)
    for n in (2, 4, 96, 192):
        x = rng.integers(p.FLOOR, 1 - p.FLOOR, size=(n, 4), dtype=np.int64)
        result = s.ceilings(x)
        pairs = list(zip(x[::2].tolist(), x[1::2].tolist(), strict=True))
        common = sum(max(a[j] + b[j] for j in range(4)) for a, b in pairs)
        separate = sum(max(u + v for u in a for v in b) for a, b in pairs)
        assert result["best_common_mdeg"] == common / (n * p.SCALE)
        assert result["independent_gain_mdeg"] == (separate - common) / (n * p.SCALE)
        assert result["both_possible_with_same_repair"] <= result["both_possible"]
    with pytest.raises(ValueError):
        s.ceilings(x[1:])


def test_coupling():
    cfg = dict(n=1000, seed=2027)
    delta = np.array([3, -3, 1, -1, 2, -2], dtype=np.int64) * p.SCALE
    assert s.interval(delta, cfg) == [0.0, 0.0]
    with pytest.raises(ValueError):
        s.interval(delta[1:], cfg)
    with pytest.raises(ValueError):
        s.compare(delta, delta[:-1])


def test_band_edge_and_missed_sign():
    low = np.array([[[-1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [3, 3, 3, 3]]], np.int64)
    assert s.challenger(low, np.ones((1, 4), np.int64))["missed_failure"] == 1
    assert s.challenger(low, None)["missed_failure"] == 0.75


@pytest.mark.parametrize(
    "fault",
    ["vote", "index", "test", "order", "dimensions", "method", "paired", "target", "direction"],
)
def test_broken(fault):
    menus, truth, dec, cfg = pair()
    if fault == "vote":
        dec["restoration"]["league"][-1] = 1
    if fault == "index":
        dec["diameter"]["league"][0][0] = 4
    if fault == "test":
        menus[0]["removed"][-1] = 13
    if fault == "order":
        dec["order"].reverse()
    if fault == "dimensions":
        dec["diameter"]["league"].pop()
    if fault == "method":
        del dec["restoration"]["gain"]
    if fault == "paired":
        menus[1]["menu"].reverse()
    if fault == "target":
        truth[2]["margins"][0][1] = p.FLOOR - 1
    if fault == "direction":
        del dec["diameter"]["native"]
    with pytest.raises(ValueError):
        s.grade(menus, truth, dec, cfg)


@pytest.mark.skipif(not p.RESULT.exists(), reason="Await held-out grades")
def test_real():
    doc = s.locked(digest(p.QUESTIONS), digest(p.PICKS), digest(p.RESULT))
    assert doc["primary"]["pairs"] == len(doc["shared_best"])
    assert len(doc["targets"]) == 2 * doc["primary"]["pairs"]
