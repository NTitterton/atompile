"""Check eligibility, complementary starts and replay of the actual edit records."""

import itertools
import random
from collections import Counter

import pytest

from atompile import cold_ring as h

s = h.s


def test_rank_with_ties():
    table = [[0] * 64 for _ in range(16)]
    model = dict(tables=dict(other=table, cold=table))
    result = h.rank("cold", model, {0}, {1}, 16)
    assert Counter(v[1] for v in result["rows"]) == dict.fromkeys([5, 6, 8, 16], 4)
    expected = []
    groups = {0}
    for k in range(2, 1000):
        w = s.name(k)
        key = int(h.c.cycle(w), 4)
        if key not in groups:
            groups.add(key)
            expected.append(w)
        if len(expected) == 16:
            break
    assert [r[0] for r in result["rows"]] == expected
    assert all(r[2] == int(r[0], 4) + 1 and r[3] == 0 for r in result["rows"])
    assert result["rejected"]["balance"] == result["rejected"]["history"] == 4
    with pytest.raises(ValueError):
        h.rank("cold", model, set(), set(), 3)


def test_cross():
    child = h.cross("0" * 16, "0" * 7 + "1" * 9)
    assert len(set(child)) == 512
    assert child == ["0" * 7 + "".join(v) for v in itertools.product("01", repeat=9)]
    assert h.cross("0" * 16, "0" * 16) == ["0" * 16]
    with pytest.raises(ValueError):
        h.cross("1", "1")


def test_parent_priority_and_edit_recovery():
    a, b, c = "0" * 16, "1" * 16, "2" * 16
    mask = s.ALL ^ s.TYPES[7]
    group = {w: [s.Outcome(v, 0, "1" * 64)] for w, v in ((a, mask), (b, h.COLD), (c, s.TORQUE))}
    first, second = h.parents(group, "cold")
    assert first == [a, c, b]
    assert second[0] == c
    assert h.parents(group, "equal") == (first, first)
    stream = h.proposals(first, second, random.Random(50), "cold", [a], 1)
    counts = Counter()
    for w, kind, x, *args in itertools.islice(stream, 600):
        left = list(x)
        if kind == "one":
            assert sum(i != j for i, j in zip(w, x, strict=True)) == 1
        else:
            if kind == "arc":
                right, offset, length, *args = args
                for j in range(offset, offset + length):
                    left[j % 16] = right[j % 16]
            for j, d in args:
                assert d != left[j]
                left[j] = d
            assert "".join(left) == w
        counts[kind] += 1
    assert set(counts) == {"one", "arc", "mutate"}
    with pytest.raises(ValueError):
        h.generation({}, "cold", set(), set(), group, 0)
    with pytest.raises(ValueError):
        h.select(group)


def test_coincidence_at_finer_steps():
    def obs(mask):
        return s.Outcome(mask, 0, "a" * 64)

    good = [obs(1), obs(s.ALL ^ 1), obs(s.ALL ^ 2)]
    bad = [obs(s.ALL), obs(s.TORQUE), obs(s.ALL ^ s.TORQUE)]
    r = h.metrics({"0" * 16: good, "1" * 16: bad})
    assert r["winner"] == "0" * 16 and r["winning"]["joint"] == 126
    assert r["above_previous"] == 1 and r["cold_max"] == 32
    assert r["starts"] == [15, 15] + [16] * 6
    assert r["cold_histogram"] == [[0, 1], [32, 1]]
