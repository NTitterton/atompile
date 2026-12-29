"""Test averaging, load selection, tie behavior and held-out angle sets."""

import pytest

from atompile import angle_transfer as t


def samples():
    a, b = "01" * 8, "2" * 16
    x = [[0] * 10 for _ in range(8)]
    y = [[0] * 10 for _ in range(8)]
    x[0][0] = 10 * t.DEN
    x[1][1] = 12 * t.DEN
    y[0][0] = y[1][0] = 8 * t.DEN
    # A very different original result must have no weight in the new-angle check.
    y[4][1] = 90 * t.DEN
    return dict(id=0, scores={a: x, b: y}, picks={"a": a, "b": b})


def test_worst_fixed_over_turn_and_no_duplicate_angles():
    r = samples()
    z = t.contrast([r], "a", "b", [0, 1])
    assert (z["mean"]["left"], z["mean"]["right"]) == (22 / 16, 1.0)
    assert (z["worst"]["left"], z["worst"]["right"]) == (6.0, 8.0)
    assert z["worst"]["lower"] == z["mean"]["higher"] == 1
    assert t.contrast([r], "a", "b", t.UNSEEN)["mean"]["numerator"] == 6 * t.DEN
    assert t.contrast([r], "a", "b", t.PHASES)["mean"]["numerator"] < 0
    assert t.contrast([r], "a", "b", [2])["worst"]["percent"] is None
    for subset in ([], [0, 0], [True], [8], [-1]):
        with pytest.raises(ValueError):
            t.read(r, "a", subset)


def test_report_scales_and_counts():
    r = samples()
    z = t.totals([r], ["a", "b"], (0, 1), {int("2" * 16, 4)})
    assert z["mean"] == 38 / 32 and z["worst"] == 7
    assert z["entries"] == z["unique"] == 2
    assert z["unbalanced"] == 1 and z["full_period"] == 0
    assert len(t.UNSEEN) == 7 and 4 not in t.UNSEEN
    for k, sub in t.GRIDS.items():
        if k != "all":
            assert set(sub).isdisjoint(t.ODD)
    assert set(t.GRIDS["quadruple"]) | set(t.ODD) == set(t.PHASES)
    with pytest.raises(ValueError):
        t.group([r], "a", "b", [0])
    with pytest.raises(ValueError):
        t.source("double", "missing")


def test_change_is_ratio_of_total_costs():
    r = samples()
    q = samples()
    q["scores"]["2" * 16][0][0] = 1 * t.DEN
    delta = t.contrast([r, q], "a", "b", [0])
    assert delta["mean"]["percent"] == 100 * 11 / 9
    assert delta["mean"]["tied"] == 0
    assert delta["same"] == 0
    assert t.contrast([r, q], "a", "a", [0])["mean"]["tied"] == 2
    assert t.contrast([r, q], "a", "a", [0])["same"] == 2
