"""Public chain inventory order, rejection ledger and drawing recovery."""

from copy import deepcopy

import pytest

from atompile import open_exchange as a


def item():
    parent = "1" * 64
    table = [
        [-1, [1, 2], 358, 170, -30, 1023],
        [-1, [1, 4], 345, 180, 3, 3],
        [1, [7, 8], 97, 205, 27, 63],
    ]
    ordered = sorted(table, key=lambda c: a.order(parent, c[0], c[1]))
    cut, other, fill = [ordered.index(t) for t in table]
    return dict(
        id="a", parent=parent, chains=ordered, pairs=[[cut, fill], [other, fill]], screen="T+DEB+"
    )


def test_decode_and_apply():
    row = item()
    assert a.check(row) == {
        "training exchange": 1,
        "reserved drawing": 1,
        "earlier evaluation exchange": 1,
        "imbalance": 1,
        "legal": 2,
    }
    assert a.exchange(row, 0) == ((1, 2), (7, 8))
    assert a.edit(row, 0, [3, 7, 8, 9]) == [1, 2, 3, 9]
    assert a.edit(row, 1, [3, 7, 8, 9]) == [1, 3, 4, 9]
    i, j = row["pairs"][0]
    assert a.fields(row["chains"][i]) == (2, 0, 170, -30, 320)
    assert a.fields(row["chains"][j]) == (2, 19, 205, 27, 192)
    with pytest.raises(ValueError):
        a.edit(row, 0, [3, 7, 9])
    for n in (True, -1, 2):
        with pytest.raises(ValueError):
            a.exchange(row, n)


def test_empty_parent():
    row = item()
    row.update(chains=[], pairs=[], screen="TT")
    assert a.check(row) == {"training exchange": 2}


@pytest.mark.parametrize(
    "issue",
    ["edge", "length", "order", "pair", "float", "ledger", "alias", "unused", "index", "overlap"],
)
def test_invalid_chain_inventory(issue):
    bad = deepcopy(item())
    i, j = bad["pairs"][0]
    if issue == "edge":
        bad["pairs"][0] = [j, i]
    if issue == "length":
        bad["chains"][j][1].append(9)
    if issue == "order":
        bad["chains"].reverse()
    if issue == "pair":
        bad["pairs"].reverse()
    if issue == "float":
        bad["chains"][i][2] = True
    if issue == "ledger":
        bad["screen"] = "TTDEB+"
    if issue == "alias":
        bad["chains"][i][1] = [1, 1]
    if issue == "unused":
        bad.update(pairs=bad["pairs"][:1], screen="+")
    if issue == "index":
        bad["pairs"][0][0] = True
    if issue == "overlap":
        bad["chains"][j][1] = [1, 7]
    with pytest.raises(ValueError):
        a.check(bad)


@pytest.mark.parametrize("value", [True, 0.0, -10, 10**15])
def test_bin_input(value):
    with pytest.raises(ValueError):
        a.magnitude(value)
