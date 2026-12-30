"""Check all changes between lines against small exhaustive reference problems."""

from fractions import Fraction

import numpy as np
import pytest

from atompile import tooth_directions as t


def optimum(lines):
    return lambda p: min(lines, key=lambda r: (p * r[1] + (1 - p) * r[2], r[0]))


def test_single_boundary_winner():
    # a wins only at the intersection. A wins only at the very end.
    cases = [("b", 100, 0), ("c", 0, 100), ("a", 50, 50), ("A", 0, 110)]
    query = optimum(cases)
    entries = [dict(period=16, **r) for r in t.intersections(query)]
    assert [r["word"] for r in entries] == ["b", "c"]
    assert [t.selection(entries, 16, p) for p in (0, 50, 75, 100)] == ["b", "a", "c", "A"]
    for bad in (-1, True, 10.5, 101):
        with pytest.raises(ValueError):
            t.selection(entries, 16, bad)
    with pytest.raises(ValueError, match="Uncovered"):
        t.selection(entries, 1, 25)


def test_all_intervals():
    # The exact integer arithmetic also works beyond the precision of a double.
    rng = np.random.default_rng(316900)
    for n in (1, 5, 31, 100):
        data = rng.integers(0, 10000, size=(n, 2))
        lines = [(i, int(x) + 10**24, int(y) + 10**24) for i, (x, y) in enumerate(data)]
        win = optimum(lines)
        entries = [dict(period=16, **r) for r in t.intersections(win)]
        for k in range(201):
            p = Fraction(k, 200)
            assert t.selection(entries, 16, 100 * p) == win(p)[0]
        assert all(
            entries[i]["right_word"] == entries[i + 1]["left_word"] for i in range(len(entries) - 1)
        )


def test_paired_contact():
    row = dict(
        turn1024=28, teeth=[0, 15], positive=list(range(16)), negative=list(reversed(range(16)))
    )
    sample = t.contact(row, 7)
    assert sample["index"] == 7
    assert t.q.at([sample], "2" + "0" * 14 + "1") == [[9, 6]]
    for field, value in (
        ("turn1024", 4),
        ("teeth", [0, 8]),
        ("teeth", [15, 0]),
        ("negative", [2] * 15),
        ("positive", [None] * 16),
        ("positive", [t.q.cost.MIN] * 16),
    ):
        with pytest.raises(ValueError):
            t.contact(dict(row, **{field: value}), 7)


def test_eligible_optima_and_opposite_order():
    # There is no coupling between repeated terms in this toy problem.
    rows = [
        dict(index=i, teeth=[i % 16], ticks=[[10, 5, 1, 8], [1, 6, 13, 9]]) for i in range(4096)
    ]
    task = rows, {0}
    curves = t.envelope(task, period=1, per_pitch=16)
    assert curves == t.envelope(task, period=1, per_pitch=16, reverse=True)
    series = [dict(period=1, **r) for r in curves]
    for share in (0, 25, 50, 90, 100):
        item = t.solve(task, period=1, positive=share, per_pitch=16)
        assert t.selection(series, 1, share) == item["word"]
        assert item["word"] != "0" * 16
    with pytest.raises(ValueError, match="balance"):
        t.evaluate(task, "0" * 16)
    for args in [dict(positive=101), dict(positive=False), dict(period=3), dict(per_pitch=2)]:
        with pytest.raises(ValueError):
            t.solve(task, **args)


def test_settings():
    word = "1" * 16
    data = t.settings("quarter", 4, word, -50, 3e-6)
    assert data["start"] == 16384 and data["span_mA"] == 81450 and data["size"] == 4096
    for args in [
        ("quarter", 9, word, 0, 0),
        ("quarter", 4, word, 0, 2e-6),
        ("previous", 1, word, 0, 0),
        ("refined", 0, word, 0, 0.11),
        ("missing", 0, word, 0, -1),
    ]:
        with pytest.raises(ValueError):
            t.settings(*args)
