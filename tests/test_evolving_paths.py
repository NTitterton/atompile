"""Validate the graph edits, membership and stopping rules independently of the solver."""

from copy import deepcopy

import pytest

from atompile import evolving_paths as e


def test_four_starts_and_cover():
    s = e.stock()
    assert s.counts == (6589, 3506, 11425)
    assert len(s.covered) == 525 and len(s.original) == 1171
    assert tuple(s.roots) == e.STARTS
    for start in s.roots.values():
        assert not s.witness(start["removed"])
        assert start["status"] == "eligible"
        assert start["margin"] < 0 and e.promptable(s.features, start["k_A2"])
        assert not e.promptable(s.features, None)
        with pytest.raises(ValueError):
            e.estimates(s.features, None)
    assert e.MASS == 121998151


def test_witness_persists():
    s = e.Stock(frozenset(), frozenset(range(100)), (), {}, {})
    start = frozenset(range(24))
    a = e.step(s, start, [30, 101], [1, 2])
    assert s.witness(a) == [101]
    b = e.step(s, a, [31, 32], [0, 3])
    assert s.witness(b) == [101] and len(b) == 24
    for remove, fill in (
        ([1, 2], [30, 101]),
        ([1], [3]),
        ([1, 2, 3], [3, 4]),
        ([2, 1], [3, 4]),
        ([1, 1], [3, 4]),
        ([1, 2], [3, 30 + 6]),
        ([1, 4], [3, 4]),
        ([True, 2], [3, 4]),
    ):
        with pytest.raises(ValueError):
            e.step(s, a, remove, fill)


def test_unsolved_cases_never_win():
    rows = [
        dict(margin=m, carbon_sha256=k)
        for m, k in [(None, "a"), (-42, "f"), (-15, "e"), (-15, "b")]
    ]
    assert [v["carbon_sha256"] for v in e.best(rows)] == ["b", "e", "f"]
    assert not e.best(rows[:1])
    with pytest.raises(ValueError):
        e.ranking(rows[0])
    assert e.shuffled("s", 1, "p", [1, 2], [3, 4]) != e.shuffled("s", 2, "p", [1, 2], [3, 4])


def test_edit_accounting():
    parents = [dict(carbon_sha256=k) for k in ("A", "B")]
    menus = [
        dict(
            parent=k,
            available=7,
            examined=4,
            novel=4,
            tried=2,
            skipped={"imbalance": 1, "repeated": 1},
            ranking="a" * 64,
        )
        for k in ("A", "B")
    ]
    children = [dict(parent=k, rank=j) for j in (0, 3) for k in ("A", "B")]
    e.assess_menu(menus, parents, children)
    with pytest.raises(ValueError):
        e.assess_menu(menus, parents, children[::-1])
    for wrong in (
        {"examined": 3},
        {"skipped": {"bogus": 2}},
        {"available": 2},
        {"tried": 3},
        {"novel": 5},
    ):
        with pytest.raises(ValueError):
            e.assess_menu([dict(menus[0], **wrong), menus[1]], parents, children)
    changed = deepcopy(children)
    changed[2]["rank"] = 0
    with pytest.raises(ValueError):
        e.assess_menu(menus, parents, changed)
