"""The grammar joins a legal restoration to every qualifying removal interaction."""

from itertools import combinations

import numpy as np
import pytest

from atompile import bridge_game as a


def lookup():
    table = np.full((97, 97), -1, np.int64)
    for i, (j, k) in enumerate(combinations(range(40), 2)):
        table[j, k] = i
    return table


def test_cut_pairs_exclude_only_new_pair():
    z = lookup()
    x = np.array([[0, 1, 2, 3, 4, 20], [0, 1, 3, 5, 9, 21]], np.uint8)
    past = a.terms(z, x)
    assert past.shape == (2, 15)
    for row, code in zip(x, past, strict=True):
        assert code.tolist() == [z[i, j] for i, j in combinations(row, 2)]
    new = np.array([[0, 1, 2, 3, 4, 11, 21, 22]], np.uint8)
    seen = a.terms(z, new)
    assert seen.shape == (1, 27)
    assert z[21, 22] not in seen
    z[11, 21] = -1
    with pytest.raises(ValueError):
        a.terms(z, new)


@pytest.mark.parametrize(
    "wrong",
    [
        [0, 1, 2, 3, 4, 5],
        [0, 1, 2, 3, 20, 21],
        [0, 1, 3, 2, 7, 20],
        [-1, 1, 2, 3, 4, 21],
        [1, 2, 3, 4, 5, 97],
        [0, 1, 2, 3, 4, 20, 21, 22],
        [0, 1, 2, 3, 4, 5, 6, 20],
        [0, 1, 2, 3, 4, 5, 20, 20],
        [0, 1, 4],
    ],
)
def test_invalid(wrong):
    with pytest.raises(ValueError):
        a.terms(lookup(), np.array([wrong]))


def test_groups():
    a.settings()
    n = 141
    bank = a.Bank(np.zeros((n, 15), int), np.tile(np.arange(n)[:, None], (1, 4)), np.zeros((n, 4)))
    other = a.Bank(bank.terms, bank.prior, bank.margin + 1)
    seed = a.SEEDS[1]
    for e in range(a.EPOCHS):
        x = a.order(bank, seed, e, "fixed")
        assert x.shape == (n // 4, 4) and np.unique(x).size == n - 1
        np.testing.assert_array_equal(x, a.order(other, seed, e, "league"))
        assert not np.array_equal(x, a.order(bank, seed, e, "supervised"))
        if e % 2:
            assert np.any(x[:16] >= 64)
        else:
            assert np.all(x[:16] < 64) and np.all(x[-3:] >= 128)


def test_bounded_adjustments():
    rng = np.random.default_rng(3049)
    base = rng.normal(0, 8, (a.CONTEXTS, 6)).astype(np.float32)
    z = rng.normal(0, 8, base.shape).astype(np.float32)
    change = a.adjustments(z, base)
    assert np.all(np.abs(change) <= 2)
    assert not a.adjustments(base, base).any()
    t = rng.integers(0, a.ACTIVE, (11, 27))
    v = a.aggregation(t, change)
    np.testing.assert_allclose(v, np.stack([np.mean(change[row], axis=0) for row in t]))
    z[a.ACTIVE :] = 1000
    np.testing.assert_array_equal(change, a.adjustments(z, base))
    with pytest.raises(ValueError):
        a.adjustments(z[: a.ACTIVE], base)


@pytest.mark.skipif(not a.DATA.exists(), reason="Await previous inventory and pair library")
def test_training_report():
    d, _, bank = a.locked(a.digest(a.DATA))
    assert d["eligible"] == len(bank)
    assert bank.terms.shape == (len(bank), 15)
    for k, t in d["batches"].items():
        assert t["fixed"] == t["league"] and t["fixed"] != t["supervised"]
        assert len(t["league"]) == a.EPOCHS and int(k) in a.SEEDS
