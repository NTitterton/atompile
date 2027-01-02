"""Check physical identity through two independent marker permutations."""

import hashlib
import random

import numpy as np
import pytest

from atompile import shuffled_cuts as s
from atompile.fetch import digest


def test_protocol_and_permutations():
    cfg = s.settings()
    assert cfg["primary"]["divisor"] == 61_440_000_000
    for split, n in s.ROWS.items():
        actual = s.orders(split, "shuffled")
        expected = random.Random(270102502 if split == "train" else 270102503)
        assert len(actual) == len(set(actual)) == n
        for pair in actual:
            assert s.validate(pair) == pair and pair[0] != pair[1]
            for order in pair:
                copy = list(range(16))
                expected.shuffle(copy)
                assert list(order) == copy
    for (cuts, openings), (rev, same), (a, b) in zip(
        s.orders("test", "shuffled"),
        s.orders("test", "mirrored"),
        s.orders("test", "standard"),
        strict=True,
    ):
        assert cuts[::-1] == rev and same == openings
        assert a == b == s.IDENTITY and set(cuts) == set(openings) == set(a)
        assert all(x != y for x, y in zip(cuts, rev, strict=True))
    assert s.orders("test", "shuffled") != s.orders("train", "shuffled")[:480]


def test_moves_both_halves():
    sample = "X00Y002311200000"
    encoding = s.p.settings()["encoding"]
    prefix, markers = s.p.question(sample, encoding)
    for view in s.VIEWS:
        for pair in s.orders("test", view)[:5]:
            text, options = s.render(sample, encoding, pair)
            assert prefix == text
            for i, j, value in zip(*pair, options, strict=True):
                assert value.split("@") == [markers[i].split("@")[0], markers[j].split("@")[1]]
                assert value.strip()[:2] == s.d.ACTIONS[i] and int(value.split("@")[1][:2]) == j


def test_game_keeps_its_physical_cells():
    axis = np.arange(1920 * 16 * 16, dtype=np.int64).reshape(1920, 16, 16)
    output = s.table(axis)
    assert not np.shares_memory(axis, output)
    pairs = s.orders("train", "shuffled")
    for row in range(1920):
        a, b = pairs[row]
        assert np.array_equal(output[row], axis[row].take(a, axis=0).take(b, axis=1))
    assert not np.array_equal(output, axis)
    for bad in (axis[:-1], axis.astype(np.float64), axis - 1):
        with pytest.raises(ValueError):
            s.table(bad)


def test_different_permutation_contract():
    for pair in [
        (s.IDENTITY,) * 3,
        ((True,) + s.IDENTITY[1:], s.IDENTITY),
        (s.IDENTITY, (0,) * 16),
        (s.IDENTITY, tuple(range(1, 17))),
        (list(s.IDENTITY), s.IDENTITY),
        (s.IDENTITY, s.IDENTITY[1:]),
    ]:
        with pytest.raises(ValueError):
            s.validate(pair)
    for split, view in [
        ("test", "mixed"),
        ("train", "mirrored"),
        ("train", "standard"),
        ("other", "standard"),
    ]:
        with pytest.raises(ValueError):
            s.orders(split, view)


def test_complete_test_panel():
    if not s.PLAN.exists():
        pytest.skip("Awaiting published drawings")
    drafts = s.fresh(digest(s.PLAN))
    assert len(drafts) == len(set(drafts)) == 480
    codes = [
        q.replace("X", str(a)).replace("Y", str(b))
        for q in drafts
        for a in range(4)
        for b in range(4)
    ]
    assert len(set(min(w[k:] + w[:k] for k in range(16)) for w in codes)) == 7680
    assert max(w.count("0") for w in codes) < 14
    with pytest.raises(ValueError):
        s.fresh(hashlib.sha256(b"x").hexdigest())
