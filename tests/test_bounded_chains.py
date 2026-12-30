"""A bounded correction changes nearby choices and never dominates a sufficiently large lead."""

import numpy as np
import pytest

from atompile import bounded_chains as b


def test_clamp_at_extremes_and_small_delta():
    markers = (" +024191522096?", " -000275474032?")
    panel = b.game.Catalog(markers, np.array([[0, 1]]))
    raw = np.array([[999, -999], [-999, 999]], dtype="f")
    init = np.zeros_like(raw)
    assert np.array_equal(b.policy(panel, raw, raw), panel.fixed())
    got = b.policy(panel, raw, init)
    assert np.array_equal(got, panel.fixed() + [0.25, -0.25])
    raw[:] = np.array([[1, 1], [2, 6]], dtype="f")
    assert np.array_equal(b.policy(panel, raw, init), panel.fixed() + [0, -np.tanh(1) / 4])
    with pytest.raises(ValueError):
        b.policy(panel, raw[:1], init[:1])
    raw[0, 1] = np.nan
    with pytest.raises(ValueError):
        b.policy(panel, raw, init)


def test_physical_ties_and_order():
    sheet = [[i, "+", 500 if i < 15 else 8] for i in reversed(range(30))]
    sheet.insert(0, [31, "B", None])
    assert b.shortlist(sheet) == list(range(10)) + list(range(20, 30))
    assert not b.shortlist([[2, "+", None]])
    for change in (sheet[1], [43, "B", 10], [80, "+", None]):
        with pytest.raises(ValueError):
            b.shortlist(sheet + [change])
    for ids in ([1], list(range(310)) + [6], list(range(300)) + [True], list(range(300)) + [65536]):
        with pytest.raises(ValueError):
            b.stamp(ids)


def test_reversed_uses():
    def item(x, y):
        return dict(pairs=[[0, 1]], chains=[[-1, x], [1, y]])

    i, j = [2, 3], [5, 6]
    got = b.reuse([item(i, j), item(j, i), item(i, [7, 8])])
    assert got == dict(unique=2, repeated=1, max_uses=2, extra=1)
