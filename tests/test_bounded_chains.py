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


def test_extended_bins():
    def chain(sign, sites, value):
        return [sign, sites, 201, 290, 14, value]

    for v in (0, 1, 3, 7, 8, 12, 530, 34000, 4555000, 999999999, 1000000000):
        c = chain(1, [12, 60], v)
        assert b.marker(c) == b.game.prompt.encode_chain(c)
    for v in (-1, True, 1.5, 2**50):
        with pytest.raises(ValueError):
            b.marker(chain(1, [12, 60], v))
    item = [chain(-1, [12, 60], 2670), chain(1, [88, 89], 13704122550)]
    parent = "f" * 64
    menus = sorted(item, key=lambda v: b.t.order(parent, *v[:2]))
    row = dict(
        id="x", parent=parent, chains=menus, pairs=[[menus.index(v) for v in item]], screen="+"
    )
    assert b.marker(item[1]).endswith("999?")
    assert b.marker(chain(1, [1, 2], 1200000000)).endswith("965?")
    assert b.large([row]) == dict(over=["x"], endpoints=1, saturated=1, largest_ppm=13704122550)
    assert len(b.catalog([row]).labels) == 2
    shape = b.geometry(row)
    assert all(x[-1] == 0 for x in shape["chains"])
    assert b.t.exchange(row, 0) == b.t.exchange(shape, 0)
    assert max(c[-1] for c in row["chains"]) == 13704122550
