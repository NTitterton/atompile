"""Combinatorial checks on ring seams, penalties, integer ties and all load signs."""

from itertools import product

import numpy as np
import pytest

from atompile import fixed_rim as fr

c, g = fr.c, fr.g


def brute(table, words, rejected):
    return min(
        (max(sum(int(row[k, j]) for k, j in enumerate(c.selected(w))) for row in table), w)
        for w in words
        if int(w, 4) not in rejected
    )


def test_boundaries():
    work = np.random.default_rng(770).integers(1, 100000, (7, 16, 256), dtype=np.int64)
    codes = np.array([0, 1, 63, 64, 2**31, 2**32 - 1, 128727657], dtype=np.int64)
    expected = []
    turned = fr.backward(work)
    assert np.array_equal(fr.backward(turned), work)
    for code in codes.tolist():
        word = g.name(code)
        answer = fr.costs(work, word)
        expected.append(max(answer))
        assert np.array_equal(fr.costs(turned, word[::-1]), answer)
    assert fr.batches(work, codes).tolist() == expected
    ends = fr.finish(work)
    for j in range(7):
        word = fr.path(work, ends, j, False)
        assert fr.costs(work, word)[j] == ends[3][j].diagonal().min()
    for i in range(4):
        h = 17 * i
        t = 37 - i
        sampled = []
        for a, b in product(range(4), repeat=2):
            word = g.name(h << 26 | t << 4 | a << 2 | b)
            chosen = c.selected(word)
            sampled.append(work[:, fr.SLOTS[11:], chosen[11:]].sum(1))
        np.testing.assert_array_equal(ends[14][:, h, t], np.min(sampled, axis=0))


def test_all_small_periods():
    work = np.random.default_rng(871).integers(0, 2500, (6, 16, 256), dtype=np.int64)
    for p in (1, 2, 4):
        words = ["".join(v) * (16 // p) for v in product("0123", repeat=p)]
        score, word = brute(work, words, {0})
        for reverse in (False, True):
            assert fr.solve(work, {0}, p, reverse=reverse) == (word, score)
            result = fr.minimax(work, {0}, p, reverse=reverse)
            assert result["word"] == word
            assert result["cost"] == score == result["path"][-1]["lower"]


def test_complete_cyclic_search():
    # Large local costs force ten teeth to prescribed values. Enumerate the remaining
    # six, including the seam. The two traversals must reach the same physical code.
    positions = (0, 1, 4, 7, 14, 15)
    start = "2013112300123302"
    work = np.random.default_rng(4901).integers(0, 1000, (5, 16, 256), dtype=np.int64)
    for i in set(range(16)) - set(positions):
        work[:, i, c.LETTERS[:, 0] != int(start[i])] += 100000
    words = []
    for digits in product("0123", repeat=6):
        v = list(start)
        for i, d in zip(positions, digits, strict=True):
            v[i] = d
        words.append("".join(v))
    # Force at least one promising leaf out by the balance rule.
    _, first = brute(work, words, set())
    blocked = {g.read(first)}
    expected, word = brute(work, words, blocked)
    for reverse in (False, True):
        assert fr.solve(work, blocked, 16, reverse=reverse) == (word, expected)
        result = fr.minimax(work, blocked, 16, reverse=reverse)
        assert (result["word"], result["cost"]) == (word, expected)
        assert result["path"][-1]["upper"] == expected
        assert all(step["lower"] <= expected <= step["upper"] for step in result["path"])


def test_restrictions_and_lexical_ties():
    work = np.zeros((2, 16, 256), np.int64)
    # Original zero costs 9 on load A. The compromise is the fourth repeated tooth.
    work[0, 0] = np.take([9, 0, 7, 6], c.LETTERS[:, 0])
    work[1, 0] = np.take([2, 8, 7, 6], c.LETTERS[:, 0])
    z = fr.minimax(work, set(), 1)
    assert [step["added"] for step in z["path"]] == [0, 1]
    assert z["word"] == "3" * 16 and z["cost"] == 6
    assert fr.minimax(work, {fr.END - 1}, 1)["word"] == "2" * 16
    assert fr.minimax(work, set(), 16)["word"] == "3" + "0" * 15
    zero = np.zeros_like(work)
    for reverse in (True, False):
        assert fr.minimax(zero, {0, 1, 2}, 16, reverse=reverse)["word"] == g.name(3)
    assert fr.solve(zero, {0}, 8) == (g.name(65537), 0)
    assert fr.period("01" * 8) == 2
    with pytest.raises(ValueError, match="No balanced"):
        fr.solve(work, {g.read(w) for w in fr.FLAT}, 1)
    with pytest.raises(ValueError, match="exclusion"):
        fr.solve(work, {fr.END}, 4)
    with pytest.raises(ValueError, match="repetition"):
        fr.solve(work, set(), 3)


def test_cost_caps():
    mat = np.zeros((2, 16, 256), dtype=np.int64)
    mat[:, 0] = fr.CAP
    assert fr.minimax(mat, set(), 16)["cost"] == fr.CAP
    for wrong in [mat[:0], mat.astype(float), mat[:, :, :255], mat + 1, mat - 1]:
        with pytest.raises(ValueError, match="angular"):
            fr.solve(wrong, set(), 16)
